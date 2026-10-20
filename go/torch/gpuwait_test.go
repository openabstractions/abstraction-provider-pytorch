package torch

import (
	"context"
	"testing"
	"time"

	"github.com/openabstractions/abstraction-resource/go/gpufault"
)

// resettingRig is a rig whose driver reset and whose adapter is not back.
func resettingRig(t *testing.T) *gpuRig {
	t.Helper()
	r := newGPURig(t)
	r.mu.Lock()
	r.probeOK = false
	r.mu.Unlock()
	r.source.events <- gpufault.Event{Kind: gpufault.Reset, Source: "WerKernel 1001 WATCHDOG"}
	waitUntil(t, func() bool { return r.guard.AdmitLoad(context.Background()) != nil })
	return r
}

// An image without a deadline waits for the driver until its caller
// cancels, with no bound of its own, and is refused gpu:resetting.
func TestImageGPUWaitWithoutDeadlineEndsAtTheCallersCancel(t *testing.T) {
	r := resettingRig(t)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	waiting := make(chan struct{}, 1)
	done := make(chan string, 1)
	go func() {
		done <- admitImageGPU(ctx, r.guard, gpufault.Fingerprint{}, func(_ int64, message string) {
			if message == "waiting for the GPU" {
				select {
				case waiting <- struct{}{}:
				default:
				}
			}
		})
	}()
	<-waiting
	select {
	case word := <-done:
		t.Fatalf("the wait ended with %q before the caller cancelled", word)
	default:
	}
	cancel()
	if word := <-done; word != gpufault.WordResetting {
		t.Fatalf("word %q", word)
	}
}

// An image whose own deadline passes while the driver is away is refused
// gpu:resetting.
func TestImageGPUWaitEndsAtRequestDeadline(t *testing.T) {
	r := resettingRig(t)
	ctx, cancel := context.WithTimeout(context.Background(), 300*time.Millisecond)
	defer cancel()
	if word := admitImageGPU(ctx, r.guard, gpufault.Fingerprint{}, func(int64, string) {}); word != gpufault.WordResetting {
		t.Fatalf("word %q", word)
	}
}

// An image whose adapter comes back before the bound proceeds.
func TestImageGPUWaitProceedsAfterTheAdapterIsBack(t *testing.T) {
	r := resettingRig(t)
	r.mu.Lock()
	r.probeOK = true
	r.mu.Unlock()
	if word := admitImageGPU(context.Background(), r.guard, gpufault.Fingerprint{}, func(int64, string) {}); word != "" {
		t.Fatalf("word %q", word)
	}
}
