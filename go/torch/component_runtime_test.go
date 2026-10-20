package torch

import (
	"crypto/sha256"
	"encoding/hex"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/openabstractions/abstraction-facade/go/programfiles"
)

// Setup places the C++ runtime file from the package's folder beside torch's DLLs,
// places it again once it is deleted, moves a file of other bytes aside,
// and stops when the package's folder lacks it.
func TestSetupPlacesTheRuntimeFileAndPlacesItAgain(t *testing.T) {
	data := []byte("the runtime file's bytes")
	sum := sha256.Sum256(data)
	pin := programfiles.File{Path: "torch/lib/msvcp140.dll", Size: int64(len(data)), SHA256: hex.EncodeToString(sum[:])}
	inputs := t.TempDir()
	if err := os.WriteFile(filepath.Join(inputs, "msvcp140.dll"), data, 0o600); err != nil {
		t.Fatal(err)
	}
	o := ComponentInstall{Component: Component{Root: t.TempDir()}, programDir: inputs,
		runtime: torchRuntime{SitePackages: "Lib/site-packages", Supplement: pin}}
	dst := filepath.Join(o.sitePackages(), "torch", "lib", "msvcp140.dll")
	if err := os.MkdirAll(filepath.Dir(dst), 0o700); err != nil {
		t.Fatal(err)
	}
	for range 2 {
		said, err := o.installSupplement()
		if err != nil || !strings.HasPrefix(said, "placed") {
			t.Fatalf("install: %q, %v", said, err)
		}
		if err := verifyFile(dst, pin); err != nil {
			t.Fatal(err)
		}
		if err := os.Remove(dst); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(dst, []byte("other bytes"), 0o600); err != nil {
		t.Fatal(err)
	}
	if said, err := o.installSupplement(); err != nil || !strings.HasPrefix(said, "moved") {
		t.Fatalf("a file of other bytes: %q, %v", said, err)
	}
	if err := verifyFile(dst, pin); err != nil {
		t.Fatal(err)
	}
	if got, _ := os.ReadFile(dst + ".aside"); string(got) != "other bytes" {
		t.Fatalf("the file of other bytes was not kept aside: %q", got)
	}
	if err := os.Remove(dst); err != nil {
		t.Fatal(err)
	}
	o.programDir = t.TempDir()
	if _, err := o.installSupplement(); err == nil {
		t.Fatal("a package folder without the declared file installed")
	}
}
