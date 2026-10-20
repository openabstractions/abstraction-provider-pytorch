package torch

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/openabstractions/abstraction-facade/go/programfiles"
	identity "github.com/openabstractions/abstraction-identity"
	wire "github.com/openabstractions/abstraction-inference/go/abstraction/inference/api"
	"github.com/openabstractions/abstraction-provider-kit/go/sandbox"
)

func TestInstallVenvUsesOnlyThePinnedLauncherAndConfig(t *testing.T) {
	root, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	o := ComponentInstall{Component: Component{Root: root}, runtime: torchRuntime{
		PythonVersion: "3.12.10", SitePackages: "Lib/site-packages",
	}}
	const template = "Lib/venv/scripts/nt/python.exe"
	o.runtime.Python = inputFile(t, o.BaseDir(), template, "pinned launcher fixture, not executable")
	ctx := context.Background()
	if err := o.installVenv(ctx); err != nil {
		t.Fatal(err)
	}
	cfg := fmt.Sprintf("home = %s\ninclude-system-site-packages = false\nversion = 3.12.10\n", o.BaseDir())
	cfgSum := sha256.Sum256([]byte(cfg))
	want := map[string]string{
		".": "directory", "Scripts": "directory", "Lib": "directory",
		filepath.FromSlash("Lib/site-packages"):  "directory",
		filepath.FromSlash("Scripts/python.exe"): o.runtime.Python.SHA256,
		"pyvenv.cfg":                             hex.EncodeToString(cfgSum[:]),
	}
	if got := inputSnapshot(t, o.Venv()); !reflect.DeepEqual(got, want) {
		t.Fatalf("venv tree: got %v, want %v", got, want)
	}
	for _, name := range []string{o.Python(), filepath.Join(o.Venv(), "pyvenv.cfg")} {
		if err := writeVenvFile(ctx, name, []byte("late writer must keep the original")); !errors.Is(err, os.ErrExist) {
			t.Fatalf("occupied leaf %s: %v", name, err)
		}
	}
	inputFile(t, o.BaseDir(), template, "changed launcher fixture, not executable")
	if err := o.installVenv(ctx); err != nil {
		t.Fatalf("reuse of a verified venv failed: %v", err)
	}
	if got := inputSnapshot(t, o.Venv()); !reflect.DeepEqual(got, want) {
		t.Fatal("an occupied leaf or a verified venv was modified")
	}
}

func TestInstallVenvRejectsAnUnpinnedLauncherBeforeCreation(t *testing.T) {
	root, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	o := ComponentInstall{Component: Component{Root: root}, runtime: torchRuntime{
		PythonVersion: "3.12.10", SitePackages: "Lib/site-packages",
	}}
	const template = "Lib/venv/scripts/nt/python.exe"
	o.runtime.Python = inputFile(t, o.BaseDir(), template, "reviewed fixture")
	inputFile(t, o.BaseDir(), template, "modified fixture")
	before := inputSnapshot(t, root)
	if err := o.installVenv(context.Background()); err == nil || !strings.Contains(err.Error(), "is not the pinned file") {
		t.Fatalf("changed source launcher: %v", err)
	}
	if after := inputSnapshot(t, root); !reflect.DeepEqual(after, before) {
		t.Fatal("an unpinned launcher caused a filesystem change")
	}
}

func TestInstallRefusesUnprovenExistingFoldersBeforeFirstEffect(t *testing.T) {
	for _, name := range []string{"part", "base", "venv", "site packages", "changed marker"} {
		t.Run(name, func(t *testing.T) {
			dir := t.TempDir()
			payload := []byte("fixture, never executed")
			sum := sha256.Sum256(payload)
			python := programfiles.File{Path: "python.exe", Size: int64(len(payload)), SHA256: hex.EncodeToString(sum[:])}
			o := ComponentInstall{
				Component: Component{Root: filepath.Join(dir, "component")}, State: filepath.Join(dir, "unused-state"),
				PythonHome: dir, Wheels: []string{dir},
				runtime: torchRuntime{Release: "fixture", Base: []programfiles.File{python}, Python: python,
					PythonVersion: "3.12.10", SitePackages: "Lib/site-packages"},
			}
			write := func(path string, data []byte) {
				t.Helper()
				if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
					t.Fatal(err)
				}
				if err := os.WriteFile(path, data, 0o600); err != nil {
					t.Fatal(err)
				}
			}
			folder := o.sitePackages()
			switch name {
			case "part":
				folder = o.BaseDir() + ".part"
			case "base":
				folder = o.BaseDir()
			case "venv":
				folder = o.Venv()
				write(filepath.Join(o.BaseDir(), "python.exe"), payload)
			default:
				write(filepath.Join(o.BaseDir(), "python.exe"), payload)
				write(o.Python(), payload)
				cfg := fmt.Sprintf("home = %s\ninclude-system-site-packages = false\nversion = 3.12.10\n", o.BaseDir())
				write(filepath.Join(o.Venv(), "pyvenv.cfg"), []byte(cfg))
				if name == "changed marker" {
					write(filepath.Join(o.Venv(), lockMarker), []byte("different lock"))
				}
			}
			write(filepath.Join(folder, "personal.txt"), []byte("preserved"))
			before := inputSnapshot(t, dir)
			want := "The files in " + folder + " can't be safely reused, so nothing was changed."
			if err := InstallComponent(context.Background(), o); err == nil || err.Error() != want {
				t.Fatalf("install did not refuse the existing folder: %v", err)
			}
			if after := inputSnapshot(t, dir); !reflect.DeepEqual(before, after) {
				t.Fatal("refusal changed existing files or created new files")
			}
			if _, err := os.Lstat(o.State); !errors.Is(err, os.ErrNotExist) {
				t.Fatalf("refusal touched unused provider state: %v", err)
			}
		})
	}
}

func TestInstallingPyTorchReportsFilesKeptAfterTheSandboxStep(t *testing.T) {
	o := ComponentInstall{Component: Component{Root: t.TempDir()}}
	o.runtime.SitePackages = "Lib/site-packages"
	if err := o.checkExistingInstall(); err != nil {
		t.Fatalf("the untouched fixture should pass the first file check: %v", err)
	}
	part := o.BaseDir() + ".part"
	if err := os.MkdirAll(part, 0o700); err != nil {
		t.Fatal(err)
	}
	notes := filepath.Join(part, "notes.txt")
	if err := os.WriteFile(notes, []byte("keep this"), 0o600); err != nil {
		t.Fatal(err)
	}
	want := "The PyTorch files in " + part + " can't be safely reused, so they were kept. PyTorch isn't ready."
	err := o.checkInstallingEngineFiles()
	var conflict installFolderConflict
	if err == nil || !strings.HasPrefix(err.Error(), want+"\n") || !errors.As(err, &conflict) || string(conflict) != part {
		t.Fatalf("the late check lost the stopped status or cause: %v", err)
	}
	if data, err := os.ReadFile(notes); err != nil || string(data) != "keep this" {
		t.Fatalf("the file check changed the fixture: %q, %v", data, err)
	}
}

func TestInstallRejectsNonlocalSourceBeforeCreatingEngine(t *testing.T) {
	root := filepath.Join(t.TempDir(), "component")
	err := InstallComponent(context.Background(), ComponentInstall{
		Component: Component{Root: root}, PythonHome: t.TempDir(), State: t.TempDir(),
		Wheels: []string{t.TempDir()}, Source: `\\unreachable.example\share\source`,
	})
	if !errors.Is(err, identity.ErrNotLocalPath) {
		t.Fatalf("nonlocal source: %v", err)
	}
	if _, err := os.Lstat(root); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("component was created before validation: %v", err)
	}
}

func TestComponentRemoveUnavailableKeepsEngineFiles(t *testing.T) {
	c := Component{Root: filepath.Join(t.TempDir(), "unowned")}
	file := filepath.Join(c.EngineDir(), "person.txt")
	if err := os.MkdirAll(filepath.Dir(file), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(file, []byte("person's data"), 0o600); err != nil {
		t.Fatal(err)
	}
	if removal, err := RemoveComponent(c, nil); removal != nil || err == nil ||
		err.Error() != "PyTorch can't be removed in this version. Nothing was changed." {
		t.Fatalf("disabled component removal: %+v, %v", removal, err)
	}
	if data, err := os.ReadFile(file); err != nil || string(data) != "person's data" {
		t.Fatalf("unowned file changed: %q (%v)", data, err)
	}
}

func TestWheelRefusesJunctionedScriptsBeforeExtraction(t *testing.T) {
	dir := t.TempDir()
	venv := filepath.Join(dir, "venv")
	outside := filepath.Join(dir, "outside")
	if err := os.MkdirAll(venv, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(outside, 0o700); err != nil {
		t.Fatal(err)
	}
	if out, err := exec.Command("cmd", "/c", "mklink", "/J", filepath.Join(venv, "Scripts"), outside).CombinedOutput(); err != nil {
		t.Skipf("junction unavailable: %v %s", err, out)
	}
	whl, _, err := buildWheel(dir, "oa_test_pkg", "1.0", map[string]string{
		"oa_test_pkg-1.0.data/scripts/escaped.py": "print('outside')",
	}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if err := installWheel(whl, filepath.Join(venv, "Lib", "site-packages"), venv); err == nil {
		t.Fatal("wheel wrote through a junctioned Scripts directory")
	}
	if _, err := os.Lstat(filepath.Join(outside, "escaped.py")); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("wheel escaped its venv: %v", err)
	}
}

func TestHostCloseReleasesSandboxBeforeSetup(t *testing.T) {
	f := newTorchFixture(t)
	h := f.imageHost(t, newFakeLeases(), nil)
	reply, _ := runImage(t, h, context.Background(), imageRequest("a lighthouse at dusk"))
	if reply.outcome != wire.ReplyOutcomeCompleted {
		t.Fatalf("image: %+v; log %s", reply, f.log())
	}
	h.Close()
	m, err := sandbox.ReadManifest(f.engine.Sandbox)
	if err != nil {
		t.Fatal(err)
	}
	s, err := sandbox.Begin(f.engine.Sandbox, m.Profile)
	if err != nil {
		t.Fatalf("Setup immediately after host close: %v", err)
	}
	if err := s.Commit(); err != nil {
		t.Fatal(err)
	}
}

func TestCopiedManifestCannotAdoptAnotherComponentProfile(t *testing.T) {
	skipLinkedMachinePython(t)
	owner, err := torchComponent()
	if err != nil {
		t.Fatal(err)
	}
	copy := Component{Root: filepath.Join(t.TempDir(), "copy")}
	if err := os.MkdirAll(copy.Root, 0o700); err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(owner.Manifest())
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(copy.Manifest(), data, 0o600); err != nil {
		t.Fatal(err)
	}
	state := t.TempDir()
	if err := InstallComponent(context.Background(), ComponentInstall{Component: copy,
		PythonHome: t.TempDir(), Wheels: []string{t.TempDir()}, State: state}); err == nil {
		t.Fatal("install adopted a cloned manifest")
	}
	if _, err := os.Lstat(copy.EngineDir()); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("install wrote before checking the cloned manifest: %v", err)
	}
	engineFile := filepath.Join(copy.EngineDir(), "person.txt")
	if err := os.MkdirAll(copy.EngineDir(), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(engineFile, []byte("person"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := RemoveComponent(copy, nil); err == nil {
		t.Fatal("remove accepted a cloned manifest")
	}
	if got, err := os.ReadFile(engineFile); err != nil || string(got) != "person" {
		t.Fatalf("remove changed a foreign tree: %q (%v)", got, err)
	}
	if launch, err := (TorchEngine{Sandbox: copy.Manifest(), State: state}).prepareSandbox(nil, ""); err == nil {
		launch.Close()
		t.Fatal("launch accepted a cloned manifest")
	}
	if got, err := os.ReadFile(copy.Manifest()); err != nil || string(got) != string(data) {
		t.Fatalf("cloned manifest changed: %v", err)
	}
	m, err := sandbox.ReadManifest(owner.Manifest())
	if err != nil || m.Phase != sandbox.PhaseReady || !sandbox.ProfileExists(m.SID) {
		t.Fatalf("original component changed: %+v (%v)", m, err)
	}
}

func TestInstallRefusesJunctionedEngineBeforeEffects(t *testing.T) {
	root := filepath.Join(t.TempDir(), "component")
	outside := filepath.Join(t.TempDir(), "outside")
	if err := os.MkdirAll(root, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(outside, 0o700); err != nil {
		t.Fatal(err)
	}
	if out, err := exec.Command("cmd", "/c", "mklink", "/J", filepath.Join(root, "engine"), outside).CombinedOutput(); err != nil {
		t.Skipf("junction unavailable: %v %s", err, out)
	}
	err := InstallComponent(context.Background(), ComponentInstall{Component: Component{Root: root},
		PythonHome: t.TempDir(), Wheels: []string{t.TempDir()}, State: t.TempDir()})
	if err == nil {
		t.Fatal("install followed the engine junction")
	}
	if entries, err := os.ReadDir(outside); err != nil || len(entries) != 0 {
		t.Fatalf("junction target was changed: %v (%v)", entries, err)
	}
	if _, err := os.Lstat(filepath.Join(root, "sandbox.json")); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("manifest was written before refusal: %v", err)
	}
}

func TestStartedEngineTransfersOwnershipBeforeHello(t *testing.T) {
	f := newTorchFixture(t, "--no-hello=1")
	sp := TorchSetPlace{Set: f.engine.Set, Options: f.engine.Options, Places: f.engine.Places, ModelRecord: f.engine.ModelRecord}
	engine, err := f.engine.start(context.Background(), sp)
	if err != nil || engine == nil || engine.bootstrap == nil {
		t.Fatalf("post-spawn engine was not returned to its owner: %v", err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if err := engine.bootstrap(ctx); !errors.Is(err, context.Canceled) {
		t.Fatalf("bootstrap did not return a readiness failure: %v", err)
	}
	engine.process.stop(stopWithin)
	if !engine.exited() {
		t.Fatal("the failed bootstrap's process or sandbox cleanup is unconfirmed")
	}
	component := Component{Root: filepath.Dir(f.engine.Sandbox)}
	profile, err := component.Profile()
	if err != nil {
		t.Fatal(err)
	}
	s, err := sandbox.Begin(f.engine.Sandbox, profile)
	if err != nil {
		t.Fatalf("Setup after the failed bootstrap: %v", err)
	}
	if err := s.Commit(); err != nil {
		t.Fatal(err)
	}
}

func TestDistinctUnicodeTwinRootsHaveDistinctProfiles(t *testing.T) {
	base := t.TempDir()
	for _, pair := range [][2]string{{"link", "linK"}, {"xs", "xſ"}} {
		var roots [2]Component
		for i, name := range pair {
			roots[i] = Component{Root: filepath.Join(base, name)}
			if err := os.Mkdir(roots[i].Root, 0o700); err != nil {
				t.Fatal(err)
			}
		}
		first, err := identity.FileKey(roots[0].Root)
		if err != nil {
			t.Fatal(err)
		}
		second, err := identity.FileKey(roots[1].Root)
		if err != nil {
			t.Fatal(err)
		}
		if first == second {
			t.Skipf("this filesystem aliases %q and %q", pair[0], pair[1])
		}
		p, err := roots[0].Profile()
		if err != nil {
			t.Fatal(err)
		}
		q, err := roots[1].Profile()
		if err != nil {
			t.Fatal(err)
		}
		if p == q {
			t.Fatalf("distinct roots share %s", p)
		}
		if len(p) != 64 || len(q) != 64 {
			t.Fatalf("custom profiles do not use the full 160-bit root digest: %q, %q", p, q)
		}
	}
}
