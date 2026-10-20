package torch

import (
	"context"
	"errors"
	"fmt"
	"path/filepath"

	"github.com/openabstractions/abstraction-facade/go/programfiles"
)

// proofVerdict is what the proofs alongside a load answered for a finished
// job.
type proofVerdict int

const (
	// proofHeld: every file matched its SHA-256, or none was proved
	// alongside; the result is kept.
	proofHeld proofVerdict = iota
	// proofMismatch: a file holds other bytes; the result is dropped, the
	// engine stops and the file is hashed again.
	proofMismatch
	// proofStopped: a proof ended without a verdict; the result is dropped
	// and the engine stops, so the next load proves the files again.
	proofStopped
	// proofWaitEnded: the caller stopped waiting before the proof
	// answered; the result is dropped and the proof runs on.
	proofWaitEnded
)

// proofOf waits for the proofs that run alongside the load of set's model
// files and answers their verdict for a finished job.
func (t *torchProcess) proofOf(ctx context.Context, set string) proofVerdict {
	t.mu.Lock()
	h := t.proofs[set]
	t.mu.Unlock()
	if h == nil {
		return proofHeld
	}
	for _, hold := range h.holds {
		err := hold.Proved(ctx)
		var mismatch *programfiles.MismatchError
		switch {
		case err == nil:
		case errors.As(err, &mismatch):
			if t.engine.Disproved != nil {
				t.engine.Disproved(filepath.FromSlash(mismatch.Path), mismatch.Digest)
			}
			t.engine.reportf("pytorch: a file of %s does not match its digest; the job's result is dropped and the engine stops: %v", set, err)
			return proofMismatch
		case ctx.Err() != nil:
			return proofWaitEnded
		default:
			t.engine.reportf("pytorch: the proof of the %s files alongside their load stopped without a verdict; the job's result is dropped and the next load proves them: %v", set, err)
			return proofStopped
		}
	}
	return proofHeld
}

// reportf sends one diagnostic to the engine's report, when it has one.
func (e TorchEngine) reportf(format string, a ...any) {
	if e.report != nil {
		e.report(fmt.Errorf(format, a...))
	}
}
