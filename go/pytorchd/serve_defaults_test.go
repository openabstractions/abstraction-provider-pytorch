package pytorchd

import (
	"bytes"
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/openabstractions/abstraction-facade/go-core/bootstrap"
	"github.com/openabstractions/abstraction-provider-kit/go/runtimeprog"
)

// Without --runtime-program pytorchd trusts only the runtime beside its own
// image. A copy started from a folder with no runtime beside it trusts no
// caller and stops before it serves or prepares any state.
func TestCopiedPytorchdWithoutRuntimeAcceptsNoCaller(t *testing.T) {
	copied := filepath.Join(t.TempDir(), "pytorchd")
	if runtime.GOOS == "windows" {
		copied += ".exe"
	}
	if programs, err := runtimeprog.At(copied, nil); err == nil {
		t.Fatalf("a copy with no runtime beside it trusts %v", programs)
	}
	self, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	beside := filepath.Join(filepath.Dir(self), "openabstractions")
	if runtime.GOOS == "windows" {
		beside += ".exe"
	}
	if _, err := os.Lstat(beside); err == nil {
		t.Skip("not run: a runtime lies beside the test binary")
	}
	t.Setenv("OA_TEST_ALLOW_INSTALLED_RUNTIME", "")
	dir := t.TempDir()
	state := filepath.Join(dir, "state")
	var out, errs bytes.Buffer
	status := run([]string{"serve", "--endpoint", filepath.Join(dir, "torch.sock"), "--state", state}, &out, &errs, noEnv)
	if status != 2 || out.Len() != 0 || !strings.Contains(errs.String(), "no installed runtime program beside this provider") {
		t.Fatalf("status %d, stdout %q, stderr %q", status, out.String(), errs.String())
	}
	if _, err := os.Lstat(state); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("provider state was prepared: %v", err)
	}
}

// The line Setup writes from the manifest names no set: pytorchd then serves
// every image set its package offers and goes on to the resource endpoint.
func TestServeLineWithoutSetsServesEveryOfferedSet(t *testing.T) {
	t.Setenv("OA_TEST_ALLOW_INSTALLED_RUNTIME", "")
	self, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	var out, errs bytes.Buffer
	status := run([]string{"serve", "--endpoint", filepath.Join(dir, "torch.sock"), "--runtime-program", self}, &out, &errs, noEnv)
	want := "resource endpoint: " + bootstrap.ErrNoTrustedInstallation.Error()
	if status != 1 || !strings.Contains(errs.String(), want) {
		t.Fatalf("status %d, stderr %q; want 1 and %q", status, errs.String(), want)
	}
}
