package torch

import (
	"context"
	"errors"
	"fmt"
	"log"
	"os"
	"path/filepath"
	"runtime"
	"sync/atomic"

	"github.com/openabstractions/abstraction-provider-kit/go/modelbytes"
	"github.com/openabstractions/abstraction-provider-kit/go/residency"
)

// errNoBorrow is a model no lender is asked for: no lender, or a platform
// whose engine maps no lent section.
var errNoBorrow = errors.New("pytorch: no model lender is asked for this file")

// sectionLendAccess is SECTION_MAP_READ | SECTION_QUERY, what the engine's
// copy of a lent section may do.
const sectionLendAccess = 0x5

// borrowProgram is the label the lender records for the process the lent
// handles reach.
const borrowProgram = "pytorch-engine"

// borrowTo asks the lender for f by its digest within ctx and lends the
// part that holds f's bytes, and a lease pipe end, through dup. The engine
// closing that end, or its exit closing exited, returns the loan. The
// lender proves the bytes beside the load; nothing here waits for a proof.
// A lender that does not answer, refuses or lends no part of f's digest
// and size is the error, and the caller reads the file itself, as it does
// for a digest whose earlier loan the lender ended as damaged. When the
// lender ends a loan the engine holds as damaged, lost(true) runs; when it
// tells the loan was released before its proof ended, lost(false) runs
// once per file. A damaged notice that comes before the engine is told the
// loan makes the caller read the file itself.
func (m *ModelMemory) borrowTo(ctx context.Context, f VideoModelFile, dup func(h uintptr, access uint32) (uintptr, error), exited <-chan struct{}, lost func(stop bool)) (string, error) {
	if m.Lender == nil || runtime.GOOS != "windows" {
		return "", errNoBorrow
	}
	if m.lenderDamaged(f.SHA256) {
		return "", fmt.Errorf("%w: its earlier loan of this file was damaged", residency.ErrNotLent)
	}
	ctx, stop := untilExited(ctx, exited)
	defer stop()
	borrowed, err := residency.BorrowFile(ctx, m.Lender, f, borrowProgram)
	if err != nil {
		return "", err
	}
	var state atomic.Int32
	// A notice already in the pipe is read ahead before the watcher's
	// read starts: a pending read holds the pipe.
	if peekDamaged(borrowed.Ended) {
		state.Store(loanDamaged)
	}
	if borrowed.Ended != 0 {
		go m.watchEnd(f, borrowed.Ended, &state, lost)
	}
	loan := borrowed.Loan
	// This process's copy of the part goes once the engine holds its own.
	defer closeLent(borrowed.Part.Handle)
	p := borrowed.Part
	section, err := dup(uintptr(p.Handle), sectionLendAccess)
	if err != nil {
		closeLent(loan.Lease)
		return "", fmt.Errorf("lend the borrowed section to the engine: %w", err)
	}
	// From here the engine may hold a copy of the section: the loan is
	// returned when the engine has gone.
	returnAtExit := func(cause error) (string, error) {
		go func() {
			if exited != nil {
				<-exited
			}
			closeLent(loan.Lease)
		}()
		return "", cause
	}
	pipe, err := newSectionPipe()
	if err != nil {
		return returnAtExit(err)
	}
	end, err := dup(pipe.writerHandle(), pipeWriteAccess)
	if err = errors.Join(err, pipe.closeWriter()); err != nil {
		pipe.closeReader()
		return returnAtExit(err)
	}
	go func() {
		if err := pipe.wait(exited); err != nil {
			log.Printf("pytorch: the borrowed %s's lease pipe: %v", f.Name, err)
			if exited != nil {
				<-exited
			}
		}
		pipe.closeReader()
		closeLent(loan.Lease)
	}()
	if !state.CompareAndSwap(loanLending, loanHeld) {
		// The engine never learns of the handles it holds; the lease pipe
		// returns the loan at its exit.
		return "", fmt.Errorf("%w: the lender found its copy of %s damaged while lending it", residency.ErrNotLent, f.Name)
	}
	return modelbytes.URI{Handle: uint64(section), Offset: uint64(p.Offset), Length: uint64(p.Length), SHA256: f.SHA256,
		Lease: uint64(end), Memory: true}.String(), nil
}

// The states of one borrowed loan.
const (
	loanLending int32 = iota
	loanHeld
	loanDamaged
)

// watchEnd reads the lender's end notice of f's loan from the read end
// ended. A damaged end marks f's digest so this provider reads it itself,
// and runs lost(true) when the engine holds the loan. A release before the
// proof ended runs lost(false) once per digest.
func (m *ModelMemory) watchEnd(f VideoModelFile, ended int64, state *atomic.Int32, lost func(stop bool)) {
	r := os.NewFile(uintptr(ended), "model lender end notice")
	//unchecked: this process's read end of the notice
	defer r.Close()
	unproven := func() {
		m.mu.Lock()
		first := !m.checked[f.SHA256]
		if m.checked == nil {
			m.checked = map[string]bool{}
		}
		m.checked[f.SHA256] = true
		m.mu.Unlock()
		if first && lost != nil {
			lost(false)
		}
	}
	if residency.ReadEnd(r, unproven) != residency.EndDamaged {
		return
	}
	m.mu.Lock()
	if m.damaged == nil {
		m.damaged = map[string]bool{}
	}
	m.damaged[f.SHA256] = true
	m.mu.Unlock()
	log.Printf("pytorch: model residency ended the loan of %s: its bytes do not match their digest; this provider reads it itself", f.Name)
	if !state.CompareAndSwap(loanLending, loanDamaged) && state.Load() == loanHeld && lost != nil {
		lost(true)
	}
}

// lenderDamaged reports whether the lender ended a loan of digest as
// damaged.
func (m *ModelMemory) lenderDamaged(digest string) bool {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.damaged[digest]
}

// lenderDamaged hands the held file final to the damage report, which has
// the inventory check it, and with stop ends the engine that holds f's
// loan the lender ended as damaged.
func (t *torchProcess) lenderDamaged(f VideoModelFile, final string, stop bool) {
	if t.engine.Disproved != nil && final != "" {
		t.engine.Disproved(filepath.FromSlash(final), f.SHA256)
	}
	if !stop {
		return
	}
	t.engine.reportf("pytorch: model residency's copy of %s does not match its digest; the engine stops", f.Name)
	if t.process != nil {
		t.process.stop(stopWithin)
	}
}
