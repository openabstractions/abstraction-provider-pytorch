//go:build windows

package torch

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// FRAME-CALLER-DEADLINE acceptance: a multi-GB section fill runs under the
// loading caller's context, and cancelling it stops the fill within a
// second. The source is a 4 GiB file of zeros whose length is set without
// writing it; the fill reads and hashes every byte, which takes far longer
// than the second the cancel is allowed.
func TestCancellingASectionFillStopsItWithinASecond(t *testing.T) {
	const size = 4 << 30
	path := filepath.Join(t.TempDir(), "model.safetensors")
	file, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := file.Truncate(size); err != nil {
		file.Close()
		t.Fatal(err)
	}
	if err := file.Close(); err != nil {
		t.Fatal(err)
	}
	digest := "sha256:" + strings.Repeat("0", 64)
	store := heldFile{path: path, digest: digest, size: size}
	ref, ok := store.Find(digest)
	if !ok {
		t.Fatal("the held file is not found by its digest")
	}
	m := &ModelMemory{}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	done := make(chan error, 1)
	go func() {
		_, err := m.lendTo(ctx, VideoModelFile{Name: "model.safetensors", Size: size, SHA256: strings.Repeat("0", 64)}, store, ref,
			func(uintptr, uint32) (uintptr, error) { return 0, errors.New("no engine takes the loan") }, nil)
		done <- err
	}()
	// The fill is under way once it has run a moment; the cancel then has a
	// multi-GB fill to stop.
	timer := time.NewTimer(300 * time.Millisecond) // product wait: the fill runs a moment before its cancel
	select {
	case err := <-done:
		timer.Stop()
		t.Fatalf("the fill ended before it was cancelled: %v", err)
	case <-timer.C:
	}
	cancelled := time.Now()
	cancel()
	err = <-done
	took := time.Since(cancelled)
	if err == nil {
		t.Fatal("a cancelled fill lent its section")
	}
	if took > time.Second {
		t.Fatalf("the fill stopped %s after its cancel; want within a second", took)
	}
}
