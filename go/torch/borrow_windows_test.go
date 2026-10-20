//go:build windows

package torch

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"os"
	"sync"
	"testing"

	"github.com/openabstractions/abstraction-provider-kit/go/modelbytes"
	lend2 "github.com/openabstractions/abstraction-storage/go/abstraction/storage/lend2"
	"golang.org/x/sys/windows"
)

// standInLender lends one in-memory section of data in this process, or
// refuses every Lend when refuse is set. returned closes when the
// borrower closes the loan's lease.
type standInLender struct {
	t        *testing.T
	data     []byte
	refuse   bool
	returned chan struct{}
	// notice, when set, receives the write end of each loan's end notice.
	notice chan windows.Handle
	// early is written to each loan's end notice before Lend returns.
	early []byte
	lends int
	once  sync.Once
}

func (l *standInLender) Lend(_, object, _ string, accepts []lend2.Delivery, _ []lend2.DeviceHandle, _ string) (lend2.LendResult, error) {
	l.lends++
	if l.refuse {
		return lend2.LendResult{Outcome: lend2.LendOutcomeNotPermitted, Detail: "the stand-in refuses"}, nil
	}
	n := uint32(len(l.data))
	section, err := windows.CreateFileMapping(windows.InvalidHandle, nil, windows.PAGE_READWRITE, 0, n, nil)
	if err != nil {
		l.t.Fatal(err)
	}
	view, err := windows.MapViewOfFile(section, windows.FILE_MAP_WRITE, 0, 0, uintptr(n))
	if err != nil {
		l.t.Fatal(err)
	}
	if err := windows.WriteProcessMemory(windows.CurrentProcess(), view, &l.data[0], uintptr(n), nil); err != nil {
		l.t.Fatal(err)
	}
	if err := windows.UnmapViewOfFile(view); err != nil {
		l.t.Fatal(err)
	}
	var reader, writer windows.Handle
	if err := windows.CreatePipe(&reader, &writer, nil, 0); err != nil {
		l.t.Fatal(err)
	}
	go func() {
		var b [1]byte
		var got uint32
		//unchecked: the read ends when the borrower closes the lease
		windows.ReadFile(reader, b[:], &got, nil)
		windows.CloseHandle(reader)
		l.once.Do(func() { close(l.returned) })
	}()
	sum := sha256.Sum256(l.data)
	var ended *int64
	if l.notice != nil {
		var r, w windows.Handle
		if err := windows.CreatePipe(&r, &w, nil, 0); err != nil {
			l.t.Fatal(err)
		}
		v := int64(r)
		ended = &v
		if len(l.early) > 0 {
			var n uint32
			if err := windows.WriteFile(w, l.early, &n, nil); err != nil {
				l.t.Fatal(err)
			}
		}
		l.notice <- w
	}
	return lend2.LendResult{Outcome: lend2.LendOutcomeLent, Ended: ended, Loan: &lend2.Loan{ID: "loan-1", Object: object, Lease: int64(writer),
		Parts: []lend2.Part{{Role: "weights", Delivery: lend2.DeliveryMapping, Digest: "sha256:" + hex.EncodeToString(sum[:]), Length: int64(n), Handle: int64(section)}}}}, nil
}
func (l *standInLender) Return(string) (lend2.ReturnResult, error)   { return lend2.ReturnResult{}, nil }
func (l *standInLender) Loans(string, int64) (lend2.LoanPage, error) { return lend2.LoanPage{}, nil }

// A model residency holds is lent to the engine as its section, and no
// fill runs; a lender that refuses leaves the load on the plain file.
func TestTheEngineBorrowsAModelResidencyHolds(t *testing.T) {
	f, store, ref := sectionFixture(t)
	data, err := os.ReadFile(store.path)
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(t.Context(), sectionFixtureBudget)
	defer cancel()
	for _, refuse := range []bool{false, true} {
		lender := &standInLender{t: t, data: data, refuse: refuse, returned: make(chan struct{})}
		fills := 0
		m := &ModelMemory{Lender: lender,
			Hold: func(int64) (func(), error) { fills++; return func() {}, nil }}
		raw, err := m.borrowOr(ctx, f, duplicateSectionFixture, nil, nil, func() (string, error) {
			return m.lendTo(ctx, f, store, ref, duplicateSectionFixture, nil)
		})
		if err != nil {
			t.Fatalf("refuse %v: %v", refuse, err)
		}
		if want := map[bool]int{false: 0, true: 1}[refuse]; fills != want {
			t.Fatalf("refuse %v: %d fills, want %d", refuse, fills, want)
		}
		u, err := modelbytes.Parse(raw)
		if err != nil {
			t.Fatal(err)
		}
		view, err := windows.MapViewOfFile(windows.Handle(u.Handle), windows.FILE_MAP_READ, 0, 0, uintptr(u.Length))
		if err != nil {
			t.Fatal(err)
		}
		got := make([]byte, u.Length)
		if err := windows.ReadProcessMemory(windows.CurrentProcess(), view, &got[0], uintptr(u.Length), nil); err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(got, data) {
			t.Fatalf("refuse %v: the engine maps %q", refuse, got)
		}
		windows.UnmapViewOfFile(view)
		windows.CloseHandle(windows.Handle(u.Handle))
		windows.CloseHandle(windows.Handle(u.Lease))
		if !refuse {
			select {
			case <-lender.returned:
			case <-ctx.Done():
				t.Fatal("closing the engine's lease end did not return the loan")
			}
		}
	}
}

// A lender whose proof beside the load finds the lent bytes damaged after
// lending ends the engine and hands the file to the damage report; the
// next load reads the provider's own copy and asks the lender nothing.
func TestALenderThatReportsDamageAfterLendingEndsTheEngine(t *testing.T) {
	f, store, ref := sectionFixture(t)
	data, err := os.ReadFile(store.path)
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(t.Context(), sectionFixtureBudget)
	defer cancel()
	lender := &standInLender{t: t, data: data, returned: make(chan struct{}), notice: make(chan windows.Handle, 1)}
	fills := 0
	m := &ModelMemory{Lender: lender, Hold: func(int64) (func(), error) { fills++; return func() {}, nil }}
	lost := make(chan struct{})
	own := func() (string, error) { return m.lendTo(ctx, f, store, ref, duplicateSectionFixture, nil) }
	raw, err := m.borrowOr(ctx, f, duplicateSectionFixture, nil, func(stop bool) {
		if stop {
			close(lost)
		}
	}, own)
	if err != nil {
		t.Fatal(err)
	}
	if fills != 0 {
		t.Fatalf("the borrowed load filled %d sections", fills)
	}
	w := <-lender.notice
	var n uint32
	if err := windows.WriteFile(w, []byte{'p', 'd'}, &n, nil); err != nil {
		t.Fatal(err)
	}
	windows.CloseHandle(w)
	select {
	case <-lost:
	case <-ctx.Done():
		t.Fatal("the damaged end notice did not end the engine")
	}
	u, err := modelbytes.Parse(raw)
	if err != nil {
		t.Fatal(err)
	}
	windows.CloseHandle(windows.Handle(u.Handle))
	windows.CloseHandle(windows.Handle(u.Lease))
	raw, err = m.borrowOr(ctx, f, duplicateSectionFixture, nil, func(bool) { t.Error("lost ran for the provider's own copy") }, own)
	if err != nil {
		t.Fatal(err)
	}
	if fills != 1 || lender.lends != 1 {
		t.Fatalf("the next load filled %d sections and asked the lender %d times, want 1 and 1", fills, lender.lends)
	}
	if u, err = modelbytes.Parse(raw); err != nil {
		t.Fatal(err)
	}
	windows.CloseHandle(windows.Handle(u.Handle))
	windows.CloseHandle(windows.Handle(u.Lease))
}

// A lender whose end notice already tells damage before the engine is told
// the loan leaves the load on the provider's own copy, and stops nothing.
// A release before the proof ended hands the file to the damage report
// once, with the engine kept.
func TestADamageNoticeBeforeTheLoanLeavesTheLoadOnTheOwnCopy(t *testing.T) {
	f, store, ref := sectionFixture(t)
	data, err := os.ReadFile(store.path)
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(t.Context(), sectionFixtureBudget)
	defer cancel()
	for _, early := range []string{"d", "u"} {
		lender := &standInLender{t: t, data: data, returned: make(chan struct{}), notice: make(chan windows.Handle, 2), early: []byte(early)}
		fills := 0
		m := &ModelMemory{Lender: lender, Hold: func(int64) (func(), error) { fills++; return func() {}, nil }}
		checks := make(chan bool, 4)
		own := func() (string, error) { return m.lendTo(ctx, f, store, ref, duplicateSectionFixture, nil) }
		loads := map[string]int{"d": 1, "u": 2}[early]
		for range loads {
			raw, err := m.borrowOr(ctx, f, duplicateSectionFixture, nil, func(stop bool) { checks <- stop }, own)
			if err != nil {
				t.Fatal(err)
			}
			u, err := modelbytes.Parse(raw)
			if err != nil {
				t.Fatal(err)
			}
			windows.CloseHandle(windows.Handle(u.Handle))
			windows.CloseHandle(windows.Handle(u.Lease))
		}
		close(lender.notice)
		for w := range lender.notice {
			windows.CloseHandle(w)
		}
		switch early {
		case "d":
			if fills != 1 || len(checks) != 0 {
				t.Fatalf("damage before the loan: %d own fills, %d reports; want 1 and 0", fills, len(checks))
			}
		case "u":
			select {
			case stop := <-checks:
				if stop {
					t.Fatal("a release before the proof ended stopped the engine")
				}
			case <-ctx.Done():
				t.Fatal("a release before the proof ended was not handed to the damage report")
			}
			if fills != 0 || len(checks) != 0 {
				t.Fatalf("unproven release: %d own fills, %d more reports; want 0 and 0", fills, len(checks))
			}
		}
	}
}
