package pytorchd

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"github.com/openabstractions/abstraction-facade/go-core/bootstrap"
	"github.com/openabstractions/abstraction-identity/fileid"
	"github.com/openabstractions/abstraction-identity/listen"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"

	"github.com/openabstractions/abstraction-identity/go/testwait"
	resource "github.com/openabstractions/abstraction-resource/go/abstraction/resource"
	"github.com/openabstractions/abstraction-resource/go/holder"
)

func noEnv(string) string { return "" }

func TestServeRequiresResourceEndpointBeforeProviderState(t *testing.T) {
	t.Setenv("OA_TEST_ALLOW_INSTALLED_RUNTIME", "")
	self, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	state := filepath.Join(dir, "state")
	base := []string{"serve", "--endpoint", filepath.Join(dir, "torch.sock"),
		"--image-model", "flux2-klein-4b-compact", "--runtime-program", self}
	for _, kind := range []string{"missing", "flag", "environment"} {
		t.Run(kind, func(t *testing.T) {
			args := append(slices.Clone(base), "--state", state)
			wantStatus, wantText := 1, "resource endpoint: "+bootstrap.ErrNoTrustedInstallation.Error()
			if kind != "missing" {
				args[len(args)-1] = "relative"
				wantStatus, wantText = 2, "--state relative is not an absolute path"
			}
			if kind == "flag" {
				args = append(args, "--resource-endpoint", "fixture-resource")
			}
			var out, diagnostics bytes.Buffer
			status := run(args, &out, &diagnostics, func(key string) string {
				if kind == "environment" && key == "ABSTRACTION_RESOURCE_ENDPOINT" {
					return "fixture-resource"
				}
				return ""
			})
			if status != wantStatus || out.Len() != 0 || !strings.Contains(diagnostics.String(), wantText) {
				t.Fatalf("status %d, stdout %q, stderr %q; want %d and %q", status, out.String(), diagnostics.String(), wantStatus, wantText)
			}
			if _, err := os.Lstat(state); !errors.Is(err, os.ErrNotExist) {
				t.Fatalf("provider state path changed: %v", err)
			}
		})
	}
}

func TestServeHostShutdownReportsConfirmation(t *testing.T) {
	t.Run("joined", func(t *testing.T) {
		runDone := make(chan struct{})
		stopped := false
		err := joinServeHost(t.Context(), func() { stopped = true }, runDone, func() error {
			close(runDone)
			return nil
		})
		if !stopped || err != nil {
			t.Fatalf("confirmed shutdown not joined: stopped=%t, err=%v", stopped, err)
		}
	})
	t.Run("retained", func(t *testing.T) {
		runDone := make(chan struct{})
		close(runDone)
		held := errors.New("lease remains held")
		err := joinServeHost(t.Context(), func() {}, runDone, func() error { return held })
		if !errors.Is(err, held) {
			t.Fatalf("retained lease diagnostic lost: %v", err)
		}
	})
	t.Run("run unconfirmed", func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		runDone := make(chan struct{})
		closed := make(chan struct{})
		err := joinServeHost(ctx, func() {}, runDone, func() error {
			close(closed)
			cancel()
			return nil
		})
		if !errors.Is(err, context.Canceled) || !strings.Contains(err.Error(), "host shutdown unconfirmed") {
			t.Fatalf("unconfirmed shutdown reported incorrectly: %v", err)
		}
		select {
		case <-closed:
		default:
			t.Fatal("host cleanup was deferred while Run was still held")
		}
		close(runDone)
	})
	t.Run("close unconfirmed", func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		runDone, release, joined := make(chan struct{}), make(chan struct{}), make(chan struct{})
		close(runDone)
		err := joinServeHost(ctx, func() {}, runDone, func() error {
			cancel()
			<-release
			close(joined)
			return nil
		})
		close(release)
		<-joined
		if !errors.Is(err, context.Canceled) || !strings.Contains(err.Error(), "host shutdown unconfirmed") {
			t.Fatalf("unfinished cleanup reported as joined: %v", err)
		}
	})
}

type unusedServeGrant struct {
	resource.Leases
	releaseErr error
	applied    bool
	releases   int
}

func (*unusedServeGrant) Acquire(string, int64, int64) (resource.AcquireResult, error) {
	return resource.AcquireResult{Outcome: resource.AcquireOutcomeAcquired, Lease: &resource.Lease{ID: "fixture-grant"}}, nil
}

func (s *unusedServeGrant) Release(id string) (resource.LeaseChangeResult, error) {
	if id != "fixture-grant" {
		return resource.LeaseChangeResult{}, fmt.Errorf("unexpected grant %q", id)
	}
	s.releases++
	if s.releaseErr == nil && s.applied {
		return resource.LeaseChangeResult{Outcome: resource.ResourceCallOutcomeOk, Change: &resource.LeaseChange{Applied: true, Lease: &resource.Lease{ID: id}}}, nil
	}
	if s.releaseErr != nil {
		return resource.LeaseChangeResult{}, s.releaseErr
	}
	return resource.LeaseChangeResult{Outcome: resource.ResourceCallOutcomeOk, Change: &resource.LeaseChange{}}, nil
}

func TestServeHostShutdownTracksAnUnusedGrant(t *testing.T) {
	ctx := t.Context()
	releaseErr := errors.New("fixture release unavailable")
	service := &unusedServeGrant{releaseErr: releaseErr}
	leases := &serveLeases{Leases: service}
	h, err := holder.New(holder.Options{Leases: leases, Resource: "memory"})
	if err != nil {
		t.Fatal(err)
	}
	startErr := errors.New("fixture start refused before spawning")
	if err := h.Ensure(ctx, "fixture", func() (holder.Component, error) {
		return holder.Component{Amount: 1, Start: func(context.Context) (holder.Owned, error) { return nil, startErr }}, nil
	}); !errors.Is(err, startErr) {
		t.Fatalf("the acquired grant did not reach the unused path: %v", err)
	}
	if lease, _ := h.Snapshot("fixture"); lease != "" || service.releases != 1 {
		t.Fatalf("the fixture must leave no resident and one failed release: lease=%q releases=%d", lease, service.releases)
	}
	runDone := make(chan struct{})
	close(runDone)
	shutdown := func() error {
		err := joinServeHost(ctx, func() {}, runDone, func() error {
			h.Close()
			return nil
		})
		return errors.Join(err, leases.unsettledReleases())
	}
	if err := shutdown(); !errors.Is(err, releaseErr) || service.releases != 2 {
		t.Fatalf("unused grant release was unconfirmed: err=%v releases=%d", err, service.releases)
	}
	service.releaseErr = nil
	if err := shutdown(); !errors.Is(err, errServeReleaseUnconfirmed) || service.releases != 3 {
		t.Fatalf("non-applied retry did not retain the pending release: err=%v releases=%d", err, service.releases)
	}
	if err := shutdown(); !errors.Is(err, errServeReleaseUnconfirmed) || service.releases != 3 {
		t.Fatalf("the holder's native non-applied result changed: err=%v releases=%d", err, service.releases)
	}
	service.applied = true
	change, err := leases.Release("fixture-grant")
	if err != nil || change.Change == nil || !change.Change.Applied {
		t.Fatalf("the caller did not receive the applied reply: %+v, %v", change, err)
	}
	if err := shutdown(); err != nil || service.releases != 4 {
		t.Fatalf("confirmed retry did not settle the earlier failure: err=%v releases=%d", err, service.releases)
	}
}

// PYTORCH-T2, T9, T11: models install refuses found files that are not the
// pinned set and records nothing; serve, engine check and models refuse a
// set, an option or a source that does not fit before anything starts.
func TestTorchCommandsRefuseBeforeAnythingStarts(t *testing.T) {
	source, err := fileid.Resolve(context.Background(), fileid.Self, t.TempDir(), fileid.Options{})
	if err != nil {
		t.Fatal(err)
	}
	from := source.Path()
	if err := os.WriteFile(filepath.Join(from, "diffusion_pytorch_model_i2v.safetensors"), []byte("not the weights"), 0o600); err != nil {
		t.Fatal(err)
	}
	state := t.TempDir()
	var out, errs bytes.Buffer
	status := run([]string{"models", "install", "--from", from, "--home", t.TempDir(), "--state", state}, &out, &errs, noEnv)
	if status != 1 || !strings.Contains(errs.String(), "not the pinned") {
		t.Fatalf("status %d, stderr %q", status, errs.String())
	}
	if entries, err := os.ReadDir(state); err != nil || len(entries) != 0 {
		t.Fatalf("a refused set left state %v: %v", entries, err)
	}
	errs.Reset()
	if status := run([]string{"models", "check", "--state", state}, &out, &errs, noEnv); status != 1 || !strings.Contains(errs.String(), "pytorchd models install") {
		t.Fatalf("check without a record: status %d, stderr %q", status, errs.String())
	}
	for _, args := range [][]string{
		{"serve", "--endpoint", "pytorch-test", "--state", state},
		{"serve", "--endpoint", "pytorch-test", "--video-model", "fastwan2.2-ti2v-5b", "--state", state},
		{"serve", "--endpoint", "pytorch-test", "--video-model", "flux2-klein-4b", "--state", state},
		{"serve", "--endpoint", "pytorch-test", "--image-model", "hummingbird-xt-i2v", "--state", state},
		{"serve", "--endpoint", "pytorch-test", "--video-model", "hummingbird-xt-i2v", "--video-model-option", "decode-dtype=f16", "--state", state},
		{"serve", "--endpoint", "pytorch-test", "--image-model", "flux2-klein-4b", "--video-model-option", "decode-dtype=bf16", "--state", state},
		{"serve", "--endpoint", "pytorch-test", "--image-model", "flux2-klein-4b", "--image-model", "flux2-klein-4b", "--state", state},
		{"serve", "--endpoint", "pytorch-test", "--image-model", "flux2-klein-4b", "--image-model", "z-image-turbo", "--image-model", "flux2-klein-4b-compact", "--state", state},
		{"serve", "--endpoint", "pytorch-test", "--video-model", "hummingbird-xt-i2v", "--image-model", "flux2-klein-4b", "--image-model", "z-image-turbo", "--state", state},
		{"serve", "--endpoint", "pytorch-test", "--image-model", "flux2-klein-4b", "--image-model", "hummingbird-xt-i2v", "--state", state},
		{"models", "install", "--set", "fastwan2.2-ti2v-5b", "--from", from, "--state", state},
		{"models", "check", "--from", from, "--state", state},
		{"engine", "install", "--state", state},
		{"engine", "check", "--python", "python.exe", "--state", state},
		{"engine", "check", "--set", "flux2-klein-4b", "--python", from + `\python.exe`, "--source", from, "--state", state},
		{"engine", "check", "--set", "unreviewed", "--python", from + `\python.exe`, "--state", state},
	} {
		errs.Reset()
		if status := run(args, &out, &errs, noEnv); status != 2 {
			t.Fatalf("%q: status %d, stderr %q", args, status, errs.String())
		}
	}
}

// The help names every command and the engine's installed containment.
func TestHelpNamesTheCommands(t *testing.T) {
	var out, errs bytes.Buffer
	if status := run(nil, &out, &errs, noEnv); status != 0 {
		t.Fatalf("status %d", status)
	}
	for _, want := range []string{"pytorchd serve", "pytorchd engine check", "pytorchd models install", "pytorchd gpu list", "Windows AppContainer"} {
		if !strings.Contains(out.String(), want) {
			t.Fatalf("help lacks %q", want)
		}
	}
}

// Naming is exercised through a real owned socket/pipe; no provider engine runs.
func TestLeafEndpointNamingAndReceiving(t *testing.T) {
	parent, err := os.MkdirTemp("", "st5-")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := os.RemoveAll(parent); err != nil {
			t.Error(err)
		}
	})
	if runtime.GOOS != "windows" {
		t.Setenv("TMPDIR", parent)
	}
	t.Setenv("XDG_RUNTIME_DIR", "")
	name := fmt.Sprintf("st5-leaf-%d", os.Getpid())
	if address, err := serveEndpoint(name); address != "" || !errors.Is(err, bootstrap.ErrNoTrustedInstallation) {
		t.Fatalf("default name escaped test refusal: %q %v", address, err)
	}
	address := filepath.Join(parent, name+".sock")
	if runtime.GOOS == "windows" {
		address = `\\.\pipe\oa-test-` + name
	}

	if actual, err := serveEndpoint(address); err != nil || actual != address {
		t.Fatalf("explicit address changed: %q %v", actual, err)
	}
	for _, explicit := range []string{`/owned/path with spaces/name.sock`, `C:\owned\path with spaces\name.sock`, `\\.\pipe\owned.Name_test`} {
		if actual, err := serveEndpoint(explicit); err != nil || actual != explicit {
			t.Fatalf("explicit %q changed to %q: %v", explicit, actual, err)
		}
	}
	listener, err := listen.Listen(address)
	if err != nil {
		t.Fatal(err)
	}
	defer listener.Close()
	ctx, cancel := testwait.ContextFrom(t, context.Background())
	defer cancel()
	stopListener := context.AfterFunc(ctx, func() { listener.Close() })
	defer stopListener()
	answered := make(chan error, 1)
	go func() {
		conn, err := listener.Accept()
		if err != nil {
			answered <- err
			return
		}
		defer conn.Close()
		stop := context.AfterFunc(ctx, func() { conn.Close() })
		defer stop()
		var request [1]byte
		if _, err = io.ReadFull(conn, request[:]); err == nil {
			if request[0] != 'q' {
				err = fmt.Errorf("unexpected request %q", request[0])
			} else {
				_, err = conn.Write([]byte{'r'})
			}
		}
		answered <- err
	}()
	conn, err := listen.Dial(address)
	if err != nil {
		t.Fatal(err)
	}
	defer conn.Close()
	stopConn := context.AfterFunc(ctx, func() { conn.Close() })
	defer stopConn()
	if _, err = conn.Write([]byte{'q'}); err != nil {
		t.Fatal(err)
	}
	var reply [1]byte
	if _, err = io.ReadFull(conn, reply[:]); err != nil || reply[0] != 'r' {
		t.Fatalf("reply %q: %v", reply, err)
	}
	if err := <-answered; err != nil {
		t.Fatal(err)
	}
}
func TestLeafEndpointRefusesBeforeProviderWork(t *testing.T) {
	for _, name := range []string{"model.v1", "model_v1", "Model", "model name"} {
		var output, diagnostics bytes.Buffer
		code := run([]string{"serve", "--endpoint", name}, &output, &diagnostics, func(string) string { return "" })
		if code != 2 || !strings.Contains(diagnostics.String(), "[a-z0-9-]+") || !strings.Contains(diagnostics.String(), "explicit absolute endpoint path") || output.Len() != 0 {
			t.Fatalf("%q: code %d, output %q, diagnostics %q", name, code, output.String(), diagnostics.String())
		}
	}
	if runtime.GOOS != "windows" {
		// A short name resolves in the runtime directory below; test binaries
		// need the opt-in to resolve installed endpoints at all.
		t.Setenv("OA_TEST_ALLOW_INSTALLED_RUNTIME", "1")
		dir := t.TempDir()
		if err := os.Chmod(dir, 0755); err != nil {
			t.Fatal(err)
		}
		t.Setenv("XDG_RUNTIME_DIR", dir)
		var output, diagnostics bytes.Buffer
		code := run([]string{"serve", "--endpoint", "leaf-v1"}, &output, &diagnostics, func(string) string { return "" })
		if code != 2 || !strings.Contains(diagnostics.String(), "private") || output.Len() != 0 {
			t.Fatalf("namespace: code %d, output %q, diagnostics %q", code, output.String(), diagnostics.String())
		}
	}
}
