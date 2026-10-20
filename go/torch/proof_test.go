package torch

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"os"
	"path/filepath"
	"testing"

	"github.com/openabstractions/abstraction-facade/go/programfiles"
	"github.com/openabstractions/abstraction-identity/go/trustedpath"
	wire "github.com/openabstractions/abstraction-inference/go/abstraction/inference/api"
)

// standingProofs is a verifier whose model files are proved alongside their
// load, and whose proof stands before its first read until release closes
// or its hold is released. standing hears each proof that stands.
func standingProofs(standing chan<- string, release <-chan struct{}) *programfiles.Verifier {
	return programfiles.NewVerifier(programfiles.Options{ACL: openACL{},
		TrustPlaced:   func(string, trustedpath.Owners) error { return trustedpath.ErrUntrusted },
		NetworkVolume: func(string) bool { return true },
		HashPause: func(ctx context.Context, path string) {
			select {
			case standing <- path:
			default:
			}
			select {
			case <-ctx.Done():
			case <-release:
			}
		},
	})
}

// A proof alongside the load that stops without a verdict drops the
// finished job's result and stops the engine, and disproves nothing.
func TestAJobWhoseProofHasNoVerdictIsDropped(t *testing.T) {
	path := filepath.Join(t.TempDir(), "model.safetensors")
	body := []byte("unproved weights")
	if err := os.WriteFile(path, body, 0o600); err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256(body)
	standing := make(chan string, 1)
	files := standingProofs(standing, nil)
	placed := programfiles.Placed{Path: path, Size: int64(len(body)), SHA256: hex.EncodeToString(sum[:]), Owners: trustedpath.MachineOwners(), Alongside: true}
	hold, err := files.LaunchPlaced(t.Context(), "set", []programfiles.Placed{placed}, filepath.Join(t.TempDir(), "set.files"))
	if err != nil {
		t.Fatal(err)
	}
	select {
	case <-standing:
	case <-t.Context().Done():
		t.Fatal("no proof ran alongside the load")
	}
	hold.Release()
	disproved := false
	p := &torchProcess{engine: TorchEngine{Disproved: func(string, string) { disproved = true }},
		proofs: map[string]*heldModels{"set": {holds: []*programfiles.Hold{hold}}}}
	if got := p.proofOf(t.Context(), "set"); got != proofStopped {
		t.Fatalf("the verdict of a proof that stopped: %v, want the result dropped and the engine stopped", got)
	}
	if disproved {
		t.Fatal("a proof without a verdict disproved the file")
	}
}

// A video whose job finished while the proof of its model files stands
// ends cancelled when the person cancels it, and nothing is kept.
func TestTorchVideoCancelledWhileItsProofStandsKeepsNothing(t *testing.T) {
	engineRuns(t)
	f := newTorchFixture(t)
	standing, release := make(chan string, 1), make(chan struct{})
	t.Cleanup(func() { close(release) })
	f.engine.Files = standingProofs(standing, release)
	h := f.host(t, newFakeLeases(), nil)
	// The request's image is the caller's own input, placed in the store
	// before the count.
	request := f.request(t, "job-1")
	before := storedFiles(f)
	op := startVideo(t, h, request)
	waitUntil(t, func() bool {
		for _, r := range f.records(t) {
			if r["event"] == "generate" {
				return true
			}
		}
		return false
	})
	select {
	case <-standing:
	default:
		t.Fatal("the model files' proof does not stand while the job ends")
	}
	if c := h.VideoServer().Cancel(context.Background(), testCaller, op); c.Outcome != wire.CancelOutcomeCancelled {
		t.Fatalf("cancel %+v", c)
	}
	observed := awaitVideo(t, h, op, wire.VideoStateCancelled, wire.VideoStateCompleted, wire.VideoStateFailed)
	if observed.Status != wire.VideoStateCancelled || observed.Delivery != nil {
		t.Fatalf("a video cancelled while its proof stands: %+v", observed)
	}
	if after := storedFiles(f); after != before {
		t.Fatalf("the cancelled video left files in the store: %d before, %d after", before, after)
	}
}

// storedFiles counts the files in the fixture's content store.
func storedFiles(f *torchFixture) int {
	n := 0
	//unchecked: a store folder that is not there holds nothing
	filepath.WalkDir(filepath.Join(f.dir, "content"), func(_ string, d os.DirEntry, err error) error {
		if err == nil && !d.IsDir() {
			n++
		}
		return nil
	})
	return n
}
