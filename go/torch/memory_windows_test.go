//go:build windows

package torch

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/openabstractions/abstraction-identity/go/testwait"
	wire "github.com/openabstractions/abstraction-inference/go/abstraction/inference/api"
	"github.com/openabstractions/abstraction-provider-kit/go/modelbytes"
	"github.com/openabstractions/abstraction-provider-kit/go/modelfiles"
	storage "github.com/openabstractions/abstraction-storage/go"
	"golang.org/x/sys/windows"
)

// Bounds fixture teardown and the real pipe reader, independent of load policy.
const sectionFixtureBudget = 5 * time.Second

func sectionFixture(t *testing.T) (VideoModelFile, heldFile, storage.Ref) {
	t.Helper()
	data := []byte("model section fixture")
	sum := sha256.Sum256(data)
	f := VideoModelFile{Name: "section.bin", Size: int64(len(data)), SHA256: hex.EncodeToString(sum[:])}
	s := heldFile{path: filepath.Join(t.TempDir(), f.Name), digest: "sha256:" + f.SHA256, size: f.Size}
	if err := os.WriteFile(s.path, data, 0600); err != nil {
		t.Fatal(err)
	}
	ref, _ := s.Find(s.digest)
	return f, s, ref
}

func duplicateSectionFixture(h uintptr, access uint32) (uintptr, error) {
	var copied windows.Handle
	self := windows.CurrentProcess()
	err := windows.DuplicateHandle(self, windows.Handle(h), self, &copied, access, false, 0)
	return uintptr(copied), err
}

func receiveSectionFixture(t *testing.T, raw string) func() {
	t.Helper()
	u, err := modelbytes.Parse(raw)
	if err != nil || !u.Memory || u.Handle == 0 || u.Lease == 0 {
		t.Fatalf("expected a real section and lease: %+v, %v", u, err)
	}
	view, err := windows.MapViewOfFile(windows.Handle(u.Handle), windows.FILE_MAP_READ, 0, 0, uintptr(u.Length))
	release := sync.OnceFunc(func() {
		if view != 0 {
			if err := windows.UnmapViewOfFile(view); err != nil {
				t.Error(err)
			}
		}
		if err := windows.CloseHandle(windows.Handle(u.Handle)); err != nil {
			t.Error(err)
		}
		if err := windows.CloseHandle(windows.Handle(u.Lease)); err != nil {
			t.Error(err)
		}
	})
	t.Cleanup(release)
	if err != nil {
		t.Fatal(err)
	}
	return release
}

type sectionWaitContext struct {
	context.Context
	waiting chan struct{}
	once    sync.Once
}

func (c *sectionWaitContext) Done() <-chan struct{} {
	c.once.Do(func() { close(c.waiting) })
	return c.Context.Done()
}

func TestTorchSectionLendingJoinsConfirmedRelease(t *testing.T) {
	f, store, ref := sectionFixture(t)
	ctx, cancel := context.WithTimeout(t.Context(), sectionFixtureBudget)
	defer cancel()
	var fills, live, peak atomic.Int32
	m := &ModelMemory{Hold: func(int64) (func(), error) {
		fills.Add(1)
		peak.Store(max(peak.Load(), live.Add(1)))
		return func() { live.Add(-1) }, nil
	}}
	first, err := m.lendTo(ctx, f, store, ref, duplicateSectionFixture, nil)
	if err != nil {
		t.Fatal(err)
	}
	releaseFirst := receiveSectionFixture(t, first)
	type result struct {
		uri string
		err error
	}
	waitingLend := func(parent context.Context) <-chan result {
		wait := &sectionWaitContext{Context: parent, waiting: make(chan struct{})}
		out := make(chan result, 1)
		go func() {
			u, err := m.lendTo(wait, f, store, ref, duplicateSectionFixture, nil)
			out <- result{u, err}
		}()
		select {
		case <-wait.waiting:
		case <-ctx.Done():
			t.Fatal("next load did not wait for the mapped section")
		}
		return out
	}
	await := func(out <-chan result) result {
		select {
		case got := <-out:
			return got
		case <-ctx.Done():
			t.Fatal("waiting load did not finish")
			return result{}
		}
	}
	abandoned, abandon := context.WithCancel(ctx)
	defer abandon()
	canceled := waitingLend(abandoned)
	abandon()
	if got := await(canceled); !errors.Is(got.err, context.Canceled) || got.uri != "" || fills.Load() != 1 || live.Load() != 1 {
		t.Fatalf("canceled waiting load reached a fill: %+v, fills %d, live %d", got, fills.Load(), live.Load())
	}
	next := waitingLend(ctx)
	if fills.Load() != 1 || live.Load() != 1 {
		t.Fatalf("a new load filled while the previous view was held: fills %d, live %d", fills.Load(), live.Load())
	}
	releaseFirst()
	got := await(next)
	if got.err != nil || fills.Load() != 2 || live.Load() != 1 || peak.Load() != 1 {
		t.Fatalf("confirmed release did not precede the next fill: %+v, fills %d, live %d, peak %d", got, fills.Load(), live.Load(), peak.Load())
	}
	m.mu.Lock()
	last := m.section
	m.mu.Unlock()
	releaseLast := receiveSectionFixture(t, got.uri)
	if last == nil {
		t.Fatal("no current loan for the last mapped section")
	}
	releaseLast()
	select {
	case <-last.done:
	case <-ctx.Done():
		t.Fatal("the last released section did not settle")
	}
	if live.Load() != 0 {
		t.Fatal("the last section retained its charge after release")
	}
}

func TestTorchSectionLendingRefusesUnconfirmedRelease(t *testing.T) {
	f, store, ref := sectionFixture(t)
	ctx, cancel := context.WithTimeout(t.Context(), sectionFixtureBudget)
	defer cancel()
	m := &ModelMemory{Hold: func(int64) (func(), error) {
		t.Error("an unknown earlier release admitted another fill")
		return nil, errors.New("unexpected fill")
	}}
	exited := make(chan struct{})
	confirmExit := sync.OnceFunc(func() { close(exited) })
	t.Cleanup(confirmExit)
	flight, err := m.beginSection(ctx, exited)
	if err != nil {
		t.Fatal(err)
	}
	var freed atomic.Bool
	settled := make(chan struct{})
	s, err := modelfiles.FillRef(ctx, nil, store, ref, func() {
		freed.Store(true)
		close(settled)
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { s.Close() })
	loan, err := s.LendTo(duplicateSectionFixture)
	if err != nil {
		t.Fatal(err)
	}
	closeRemote := sync.OnceFunc(func() {
		if err := windows.CloseHandle(windows.Handle(loan.Handle())); err != nil {
			t.Error(err)
		}
	})
	t.Cleanup(closeRemote)
	if err := s.Close(); err != nil {
		t.Fatal(err)
	}
	pipe, err := newSectionPipe()
	if err != nil {
		t.Fatal(err)
	}
	defer pipe.closeWriter()
	// A closed local read end gives a real read failure, rather than EOF
	// from the receiver closing its write end.
	pipe.closeReader()
	go m.observeSectionRelease(flight, loan, pipe, exited)
	select {
	case <-flight.done:
	case <-ctx.Done():
		t.Fatal("the read failure did not reach waiting loads")
	}
	if u, err := m.lendTo(ctx, f, store, ref, duplicateSectionFixture, nil); u != "" ||
		!errors.Is(err, errSectionReleaseUnconfirmed) || !errors.Is(err, windows.ERROR_INVALID_HANDLE) || freed.Load() {
		t.Errorf("unconfirmed release admitted a loan: %q, %v, freed %t", u, err, freed.Load())
	}
	closeRemote()
	confirmExit()
	select {
	case <-settled:
	case <-ctx.Done():
		t.Fatal("the confirmed exit did not settle the earlier loan")
	}
}

func TestTorchSectionLendingJoinsPendingReadOnConfirmedExit(t *testing.T) {
	f, store, ref := sectionFixture(t)
	ctx, cancel := context.WithTimeout(t.Context(), sectionFixtureBudget)
	defer cancel()
	exited := make(chan struct{})
	confirmExit := sync.OnceFunc(func() { close(exited) })
	t.Cleanup(confirmExit)
	var charged atomic.Bool
	m := &ModelMemory{Hold: func(int64) (func(), error) {
		charged.Store(true)
		return func() { charged.Store(false) }, nil
	}}
	raw, err := m.lendTo(ctx, f, store, ref, duplicateSectionFixture, exited)
	if err != nil {
		t.Fatal(err)
	}
	release := receiveSectionFixture(t, raw)
	u, err := modelbytes.Parse(raw)
	if err != nil {
		t.Fatal(err)
	}
	// This fixture owns an extra writer to prevent EOF after receiver cleanup.
	writer, err := duplicateSectionFixture(uintptr(u.Lease), pipeWriteAccess)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := windows.CloseHandle(windows.Handle(writer)); err != nil {
			t.Error(err)
		}
	})
	m.mu.Lock()
	flight := m.section
	m.mu.Unlock()
	if flight == nil {
		t.Fatal("the pending read has no loan reservation")
	}
	release()
	select {
	case <-flight.done:
		t.Fatal("the unresolved read settled before confirmed exit")
	default:
	}
	if !charged.Load() {
		t.Fatal("the unresolved loan released its charge")
	}
	var written uint32
	if err := windows.WriteFile(windows.Handle(writer), []byte{1}, &written, nil); err != nil || written != 1 {
		t.Fatalf("the private pipe reader closed before confirmed exit: wrote %d, error %v", written, err)
	}
	confirmExit()
	select {
	case <-flight.done:
	case <-ctx.Done():
		t.Fatal("confirmed exit did not interrupt and join the unresolved pipe read")
	}
	if charged.Load() || flight.err != nil {
		t.Fatalf("confirmed exit did not settle the loan: charged %t, error %v", charged.Load(), flight.err)
	}
	if err := windows.WriteFile(windows.Handle(writer), []byte{1}, &written, nil); err == nil {
		t.Fatal("the private pipe reader was still open after the loan settled")
	}
}

func TestTorchSectionLendingRetainsAfterLeaseDuplicationFailure(t *testing.T) {
	f, store, ref := sectionFixture(t)
	ctx, cancel := context.WithTimeout(t.Context(), sectionFixtureBudget)
	defer cancel()
	exited := make(chan struct{})
	confirmExit := sync.OnceFunc(func() { close(exited) })
	t.Cleanup(confirmExit)
	var fills atomic.Int32
	settled := make(chan struct{})
	m := &ModelMemory{Hold: func(int64) (func(), error) {
		fills.Add(1)
		return sync.OnceFunc(func() { close(settled) }), nil
	}}
	dupFailure := errors.New("fixture could not duplicate the lease writer")
	var remote uintptr
	dup := func(h uintptr, access uint32) (uintptr, error) {
		if remote != 0 {
			return 0, dupFailure
		}
		var err error
		remote, err = duplicateSectionFixture(h, access)
		return remote, err
	}
	raw, err := m.lendTo(ctx, f, store, ref, dup, exited)
	if remote == 0 {
		t.Fatalf("the real section was never duplicated: %v", err)
	}
	closeRemote := sync.OnceFunc(func() {
		if err := windows.CloseHandle(windows.Handle(remote)); err != nil {
			t.Error(err)
		}
	})
	t.Cleanup(closeRemote)
	if raw != "" || !errors.Is(err, errSectionReleaseUnconfirmed) || !errors.Is(err, dupFailure) {
		t.Fatalf("lease writer failure was not preserved: %q, %v", raw, err)
	}
	view, err := windows.MapViewOfFile(windows.Handle(remote), windows.FILE_MAP_READ, 0, 0, uintptr(f.Size))
	if err != nil {
		t.Fatal(err)
	}
	unmap := sync.OnceFunc(func() {
		if err := windows.UnmapViewOfFile(view); err != nil {
			t.Error(err)
		}
	})
	t.Cleanup(unmap)
	select {
	case <-settled:
		t.Fatal("the already duplicated section settled before confirmed exit")
	default:
	}
	if raw, err := m.lendTo(ctx, f, store, ref, duplicateSectionFixture, nil); raw != "" ||
		!errors.Is(err, dupFailure) || fills.Load() != 1 {
		t.Fatalf("a pending section admitted another fill: %q, %v, fills %d", raw, err, fills.Load())
	}
	unmap()
	closeRemote()
	confirmExit()
	select {
	case <-settled:
	case <-ctx.Done():
		t.Fatal("confirmed exit did not settle the already duplicated section")
	}
}

func TestTorchSectionPipeSkipsSubmissionAfterConfirmedExit(t *testing.T) {
	pipe, err := newSectionPipe()
	if err != nil {
		t.Fatal(err)
	}
	defer pipe.closeReader()
	defer pipe.closeWriter()
	exited := make(chan struct{})
	close(exited)
	read, err := pipe.submitRead(exited)
	if read != nil {
		// Join any request before closing its handles, even on regression.
		pipe.joinRead(read, exited)
		t.Fatal("confirmed exit preceded submission, but a read was submitted")
	}
	if err != nil {
		t.Fatalf("confirmed exit should settle without submitting a read: %v", err)
	}
}

func TestTorchSectionPipeJoinsNativeReadAfterConfirmedExit(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), sectionFixtureBudget)
	defer cancel()
	pipe, err := newSectionPipe()
	if err != nil {
		t.Fatal(err)
	}
	defer pipe.closeReader()
	defer pipe.closeWriter()
	exited := make(chan struct{})
	read, err := pipe.submitRead(exited)
	if err != nil || read == nil {
		t.Fatalf("submit actual pipe read: %v", err)
	}
	var transferred uint32
	pending := windows.GetOverlappedResult(pipe.reader, &read.op, &transferred, false)
	close(exited)
	done := make(chan error, 1)
	go func() { done <- pipe.joinRead(read, exited) }()
	select {
	case err = <-done:
	case <-ctx.Done():
		// Release the fixture writer and drain the read before reporting failure.
		pipe.closeWriter()
		<-done
		t.Fatal("confirmed exit did not cancel the pending read with its writer still open")
	}
	if !errors.Is(pending, windows.ERROR_IO_INCOMPLETE) || !errors.Is(err, windows.ERROR_OPERATION_ABORTED) {
		t.Fatalf("expected a pending read and joined cancellation: before %v, after %v", pending, err)
	}
}

// INF-MS9, KIT-MB1..KIT-MB4: with ModelMemory the sandboxed engine receives
// each model file as a sealed memory section OA fills from the held file
// when the engine's load asks for it, with a lease; the engine's real
// receiver maps it inside its AppContainer and the bytes are the pin's; each
// section's holding is taken for the file's size and released once the
// engine has released the section, so the sections are not all held at
// once.
func TestTorchEngineReceivesOAFilledSections(t *testing.T) {
	engineRuns(t)
	f := newTorchFixture(t)
	if f.engine.Sandbox == "" {
		t.Skip("no sandbox component: sections are lent only to a contained engine")
	}
	records, err := modelfiles.OpenSpanRecords(filepath.Join(t.TempDir(), "spans"))
	if err != nil {
		t.Fatal(err)
	}
	var mu sync.Mutex
	var held []int64
	var live, peak int64
	released := 0
	f.engine.Memory = &ModelMemory{Records: records, Hold: func(n int64) (func(), error) {
		mu.Lock()
		defer mu.Unlock()
		held = append(held, n)
		live += n
		peak = max(peak, live)
		return func() {
			mu.Lock()
			released++
			live -= n
			mu.Unlock()
		}, nil
	}}
	h := f.host(t, newFakeLeases(), nil)
	op := startVideo(t, h, f.request(t, "job-sections"))
	observed := awaitVideo(t, h, op, wire.VideoStateCompleted, wire.VideoStateFailed)
	if observed.Status != wire.VideoStateCompleted {
		t.Fatalf("observed %+v; log %s", observed, f.log())
	}
	records0 := f.records(t)
	files := records0[0]["load"].(map[string]any)["files"].(map[string]any)
	var sizes []int64
	for _, file := range f.engine.Set.Files {
		entry := files[file.Role].(map[string]any)
		if entry["lend"] != "memory" || entry["role"] != file.Role || entry["uri"] != nil || entry["path"] != nil {
			t.Fatalf("%s is not lent on demand: %v", file.Role, entry)
		}
		sizes = append(sizes, file.Size)
	}
	deadline := testwait.Deadline(t)
	for {
		mu.Lock()
		n, got := released, slices.Clone(held)
		mu.Unlock()
		if n == len(sizes) {
			slices.Sort(got)
			slices.Sort(sizes)
			if !slices.Equal(got, sizes) {
				t.Fatalf("memory held %v, want the files' sizes %v", got, sizes)
			}
			var total int64
			for _, n := range sizes {
				total += n
			}
			mu.Lock()
			top := peak
			mu.Unlock()
			if len(sizes) > 2 && top >= total {
				t.Fatalf("every section was held at once: peak %d of %d bytes", top, total)
			}
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("%d of %d sections were freed after the engine loaded them; log %s", n, len(sizes), f.log())
		}
		time.Sleep(20 * time.Millisecond)
	}
}

// archiveStore stands in for the download archive (abstraction-download
// archive.Store): a store over one folder of files named by their hex
// digest, which records the references a reader refused.
type archiveStore struct {
	dir     string
	mu      sync.Mutex
	found   int
	refused []string
}

func (a *archiveStore) Name() string { return "download-archive" }
func (a *archiveStore) Find(digest string) (storage.Ref, bool) {
	p := filepath.Join(a.dir, strings.TrimPrefix(digest, "sha256:"))
	st, err := os.Stat(p)
	if err != nil {
		return storage.Ref{}, false
	}
	a.mu.Lock()
	a.found++
	a.mu.Unlock()
	return storage.NewRef(a.Name(), digest, p, st.Size()), true
}
func (a *archiveStore) Place(string, int64) (storage.Ref, error) {
	return storage.Ref{}, storage.ErrReadOnly
}
func (a *archiveStore) Path(r storage.Ref) string { return storage.Locator(r) }
func (a *archiveStore) Refused(r storage.Ref, _ error) {
	a.mu.Lock()
	a.refused = append(a.refused, r.Digest)
	a.mu.Unlock()
}

// archiveFixture moves the set's first model file from where it was placed
// into an archive stand-in, holding wrong bytes of its size when bad.
func archiveFixture(t *testing.T, bad bool) (*torchFixture, *archiveStore, VideoModelFile) {
	t.Helper()
	f := newTorchFixture(t)
	if f.engine.Sandbox == "" {
		t.Skip("no sandbox component: the archive reaches only a contained engine")
	}
	records, err := modelfiles.OpenSpanRecords(filepath.Join(t.TempDir(), "spans"))
	if err != nil {
		t.Fatal(err)
	}
	a := &archiveStore{dir: t.TempDir()}
	f.engine.Memory = &ModelMemory{Records: records}
	f.engine.Archive = a
	file := f.engine.Set.Files[0]
	placed := loosePlaces(f.engine.Places)[file.Name]
	data, err := os.ReadFile(placed)
	if err != nil {
		t.Fatal(err)
	}
	if bad {
		data[0] ^= 0xff
	}
	if err := os.WriteFile(filepath.Join(a.dir, file.SHA256), data, 0o600); err != nil {
		t.Fatal(err)
	}
	// The local copy is gone; the places record still names it.
	if err := os.Remove(placed); err != nil {
		t.Fatal(err)
	}
	return f, a, file
}

// PYTORCH-T12, storage STO-D2: a model file missing where it was placed is
// filled from the archive, proved and lent, and the engine loads; the other
// files come from where they were placed.
func TestTorchFillsAMissingModelFileFromTheArchive(t *testing.T) {
	engineRuns(t)
	f, a, file := archiveFixture(t, false)
	h := f.host(t, newFakeLeases(), nil)
	op := startVideo(t, h, f.request(t, "job-archive"))
	observed := awaitVideo(t, h, op, wire.VideoStateCompleted, wire.VideoStateFailed)
	if observed.Status != wire.VideoStateCompleted {
		t.Fatalf("observed %+v; log %s", observed, f.log())
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.found == 0 || len(a.refused) != 0 {
		t.Fatalf("the archive was asked %d times and refused %v", a.found, a.refused)
	}
	entry := f.records(t)[0]["load"].(map[string]any)["files"].(map[string]any)[file.Role].(map[string]any)
	if entry["lend"] != "memory" || entry["path"] != nil {
		t.Fatalf("%s reached the engine as %v", file.Role, entry)
	}
}

// DL-R44: archive bytes that differ from the digest are refused before any
// engine maps them, the archive's bad-bytes rule is applied, and the load
// fails until the file is placed or downloaded.
func TestTorchRefusesDifferingArchiveBytes(t *testing.T) {
	engineRuns(t)
	f, a, file := archiveFixture(t, true)
	h := f.host(t, newFakeLeases(), nil)
	op := startVideo(t, h, f.request(t, "job-archive-bad"))
	observed := awaitVideo(t, h, op, wire.VideoStateCompleted, wire.VideoStateFailed)
	if observed.Status != wire.VideoStateFailed {
		t.Fatalf("differing archive bytes loaded: %+v", observed)
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	if len(a.refused) != 1 || a.refused[0] != "sha256:"+file.SHA256 {
		t.Fatalf("the archive's rule was applied to %v", a.refused)
	}
}

// R35 review: an archive file of another size than the pin is never used.
// The section is counted at the pinned size, so a larger file would commit
// memory outside the card lease before its digest check.
func TestTorchSkipsAnArchiveFileOfAnotherSize(t *testing.T) {
	engineRuns(t)
	f, a, file := archiveFixture(t, false)
	archived, err := os.OpenFile(filepath.Join(a.dir, file.SHA256), os.O_APPEND|os.O_WRONLY, 0)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := archived.Write(make([]byte, 4096)); err != nil {
		t.Fatal(err)
	}
	archived.Close()
	h := f.host(t, newFakeLeases(), nil)
	op := startVideo(t, h, f.request(t, "job-archive-size"))
	observed := awaitVideo(t, h, op, wire.VideoStateCompleted, wire.VideoStateFailed)
	if observed.Status != wire.VideoStateFailed {
		t.Fatalf("an archive file of another size loaded: %+v", observed)
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	if len(a.refused) != 0 {
		t.Fatalf("the archive file was filled and refused: %v", a.refused)
	}
}
