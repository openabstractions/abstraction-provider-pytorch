package torch

import (
	"context"
	"sync"
	"testing"
	"time"

	"github.com/openabstractions/abstraction-resource/go/gpufault"
)

func standbyRig(t *testing.T) *gpuRig {
	t.Helper()
	r := newGPURig(t)
	r.source.events <- gpufault.Event{Kind: gpufault.StandbyEnter, Source: "Kernel-Power 506"}
	waitUntil(t, func() bool { return r.guard.AdmitLoad(context.Background()) != nil })
	return r
}

// An image without a deadline waits in standby until its caller cancels,
// with no bound of its own, and is refused gpu:standby.
func TestImageGPUWaitWithoutDeadlineEndsAtTheCallersCancel(t *testing.T) {
	r := standbyRig(t)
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
	if word := <-done; word != gpufault.WordStandby {
		t.Fatalf("word %q", word)
	}
}

// expiring is a caller context with a deadline the test reaches when it
// chooses: Err is context.DeadlineExceeded once expire runs.
type expiring struct {
	context.Context
	done chan struct{}
	once sync.Once
}

func newExpiring() *expiring {
	return &expiring{Context: context.Background(), done: make(chan struct{})}
}

func (e *expiring) Deadline() (time.Time, bool) { return time.Now().Add(time.Hour), true }
func (e *expiring) Done() <-chan struct{}       { return e.done }
func (e *expiring) Err() error {
	select {
	case <-e.done:
		return context.DeadlineExceeded
	default:
		return nil
	}
}
func (e *expiring) expire() { e.once.Do(func() { close(e.done) }) }

// An image whose own deadline passes in standby is refused gpu:standby.
func TestImageGPUWaitEndsAtRequestDeadline(t *testing.T) {
	r := standbyRig(t)
	ctx, cancel := context.WithTimeout(context.Background(), 300*time.Millisecond)
	defer cancel()
	if word := admitImageGPU(ctx, r.guard, gpufault.Fingerprint{}, func(int64, string) {}); word != gpufault.WordStandby {
		t.Fatalf("word %q", word)
	}
}

// An image whose standby clears before the bound proceeds.
func TestImageGPUWaitProceedsAfterWake(t *testing.T) {
	r := standbyRig(t)
	go func() {
		time.Sleep(300 * time.Millisecond)
		r.source.events <- gpufault.Event{Kind: gpufault.StandbyExit, Source: "Kernel-Power 507"}
	}()
	if word := admitImageGPU(context.Background(), r.guard, gpufault.Fingerprint{}, func(int64, string) {}); word != "" {
		t.Fatalf("word %q", word)
	}
}
