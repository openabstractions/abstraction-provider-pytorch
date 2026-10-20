package torch

import (
	"crypto/sha256"
	"encoding/hex"
	"os"
	"path/filepath"
	"testing"

	"github.com/openabstractions/abstraction-facade/go/programfiles"
	"github.com/openabstractions/abstraction-provider-kit/go/sandbox"
)

// The engine package's folder supplies the C++ runtime file: Setup installs
// the engine from a stand-in bundle that lacks it and places the package's
// pinned copy beside torch's DLLs, an installed engine without the file (a
// venv from before the package carried it) gets it at the next install, and
// the engine's start check proves it with the other engine files.
// OA_PYTORCH_PACKAGE_TOOLS names a built package's staged tools folder, which
// is then checked against the engine's real pin.
func TestThePackageFolderSuppliesTheRuntimeFileAtInstallAndUpdate(t *testing.T) {
	skipLinkedMachinePython(t)
	base, err := basePython()
	if err != nil {
		t.Skipf("no machine CPython: %v", err)
	}
	home := filepath.Dir(base)
	rt, err := pinsOf(home)
	if err != nil {
		t.Fatal(err)
	}
	tools := os.Getenv("OA_PYTORCH_PACKAGE_TOOLS")
	pin := torchMSVCP140
	if tools == "" {
		tools = t.TempDir()
		data := []byte("the package's runtime file")
		sum := sha256.Sum256(data)
		pin = programfiles.File{Path: torchMSVCP140.Path, Size: int64(len(data)), SHA256: hex.EncodeToString(sum[:])}
		if err := os.WriteFile(filepath.Join(tools, "msvcp140.dll"), data, 0o600); err != nil {
			t.Fatal(err)
		}
	}
	rt.Supplement = pin
	dir, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	_, wheelSum, err := buildWheel(filepath.Join(dir, "wheels"), "oa_test_pkg", "1.0",
		map[string]string{"oa_test_pkg/__init__.py": "VALUE = 7\n", "torch/lib/stand-in.txt": "torch's DLL folder\n"}, nil)
	if err != nil {
		t.Fatal(err)
	}
	c := Component{Root: filepath.Join(dir, "component")}
	state := filepath.Join(dir, "work", "state", "torch")
	install := ComponentInstall{Component: c, PythonHome: home, Wheels: []string{filepath.Join(dir, "wheels")},
		State: state, runtime: rt, lock: lockFor([3]string{"oa-test-pkg", "1.0", wheelSum}), programDir: tools}
	ctx := t.Context()
	t.Cleanup(func() {
		removal, err := removeComponent(c, nil, sandbox.Remove, sandbox.Profiles, removeTree)
		if err != nil || !removal.ProfileDeleted {
			t.Errorf("the component's removal %+v: %v", removal, err)
		}
	})
	dst := filepath.Join(install.sitePackages(), filepath.FromSlash(pin.Path))
	if err := InstallComponent(ctx, install); err != nil {
		t.Fatalf("install from a bundle without the runtime file: %v", err)
	}
	if err := verifyFile(dst, pin); err != nil {
		t.Fatalf("the first install placed no runtime file: %v", err)
	}
	if err := os.Remove(dst); err != nil {
		t.Fatal(err)
	}
	if err := InstallComponent(ctx, install); err != nil {
		t.Fatalf("the update install: %v", err)
	}
	if err := verifyFile(dst, pin); err != nil {
		t.Fatalf("the update placed no runtime file: %v", err)
	}
	engine := TorchEngine{Python: c.Python(), State: state, runtime: rt,
		Files: programfiles.NewVerifier(programfiles.Options{ACL: openACL{}})}
	files, err := engine.engineFiles()
	if err != nil {
		t.Fatal(err)
	}
	if err := engine.Files.CheckPlaced(ctx, "the PyTorch engine", placedOf(files), engine.engineRecord()); err != nil {
		t.Fatalf("the start check refused the installed engine: %v", err)
	}
}
