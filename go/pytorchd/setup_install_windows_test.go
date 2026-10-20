package pytorchd

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"

	"github.com/openabstractions/abstraction-identity/go/privatedir"
	"github.com/openabstractions/abstraction-provider-pytorch/go/torch"
	"golang.org/x/sys/windows"
)

func setupInstallFixture(t *testing.T) (local, root, inputs, state string) {
	t.Helper()
	if runtime.GOARCH != "amd64" {
		t.Skip("the shipped PyTorch stack is Windows x64")
	}
	local = t.TempDir()
	oa := filepath.Join(local, "OA")
	engine := filepath.Join(oa, "e")
	pytorch := filepath.Join(engine, "pt")
	stage := filepath.Join(pytorch, "fixture")
	root, inputs = filepath.Join(stage, "c"), filepath.Join(stage, "i")
	state = filepath.Join(oa, "p", "pt")
	source := filepath.Join(inputs, "source")
	if err := privatedir.Make(oa); err != nil {
		t.Fatal(err)
	}
	user, err := windows.GetCurrentProcessToken().GetTokenUser()
	if err != nil {
		t.Fatal(err)
	}
	setSetupInstallDACL(t, oa, user.User.Sid.String(), "")
	for _, path := range []string{engine, pytorch, stage, root, inputs, filepath.Join(inputs, "python"),
		filepath.Join(inputs, "wheels"), source, filepath.Join(source, "infer")} {
		makeSetupInstallEntry(t, path, user.User.Sid, true)
	}
	oldElevated, oldData, oldInstall := setupInstallRefuseElevated, setupInstallAccountData, installSetupComponent
	t.Cleanup(func() {
		setupInstallRefuseElevated, setupInstallAccountData, installSetupComponent = oldElevated, oldData, oldInstall
	})
	setupInstallRefuseElevated = func() error { return nil }
	setupInstallAccountData = func() (string, error) { return local, nil }
	installSetupComponent = func(context.Context, torch.ComponentInstall) error {
		t.Fatal("refusal reached the component installer")
		return nil
	}
	return local, root, inputs, state
}

func makeSetupInstallEntry(t *testing.T, path string, account *windows.SID, directory bool) {
	t.Helper()
	var err error
	if directory {
		err = os.Mkdir(path, 0o700)
	} else {
		err = os.WriteFile(path, []byte("inert package fixture"), 0o600)
	}
	if err != nil {
		t.Fatal(err)
	}
	// Choose the fixture account even on a runner whose default token owner
	// is Administrators. Keep the new entry's inherited DACL.
	if err := windows.SetNamedSecurityInfo(path, windows.SE_FILE_OBJECT, windows.OWNER_SECURITY_INFORMATION,
		account, nil, nil, nil); err != nil {
		t.Fatal(err)
	}
}

func setSetupInstallDACL(t *testing.T, path, account, extra string) {
	t.Helper()
	sd, err := windows.SecurityDescriptorFromString(fmt.Sprintf("D:P(A;OICI;FA;;;%s)(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)%s", account, extra))
	if err != nil {
		t.Fatal(err)
	}
	list, _, err := sd.DACL()
	if err != nil {
		t.Fatal(err)
	}
	if err := windows.SetNamedSecurityInfo(path, windows.SE_FILE_OBJECT,
		windows.DACL_SECURITY_INFORMATION|windows.PROTECTED_DACL_SECURITY_INFORMATION, nil, nil, list, nil); err != nil {
		t.Fatal(err)
	}
}

func setupInstallArgs(root, inputs, wheel, state string) []string {
	return []string{"setup", "install", "--root", root, "--python-home", filepath.Join(inputs, "python"),
		"--wheels", wheel, "--source", filepath.Join(inputs, "source", "infer"), "--state", state, "--no-compile"}
}

func TestSetupInstallRefusesElevatedBeforeFolderAdmission(t *testing.T) {
	_, root, inputs, state := setupInstallFixture(t)
	setupInstallRefuseElevated = func() error { return errors.New("the installing process is elevated") }
	setupInstallAccountData = func() (string, error) {
		t.Fatal("elevated installation consulted an account path")
		return "", nil
	}
	var out, failure bytes.Buffer
	if code := run(setupInstallArgs(root, inputs, filepath.Join(inputs, "wheels"), state), &out, &failure, noEnv); code != 1 || out.Len() != 0 || !strings.Contains(failure.String(), "run installation as the account that will use PyTorch") {
		t.Fatalf("elevated install = %d, stdout %q, stderr %q", code, out.String(), failure.String())
	}
	if _, err := os.Stat(state); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("elevated install created provider state: %v", err)
	}
}

func TestSetupInstallRefusesForeignRootAndWheelFolders(t *testing.T) {
	_, ownRoot, inputs, state := setupInstallFixture(t)
	foreign := t.TempDir()
	ownWheel := filepath.Join(inputs, "wheels")
	for _, tc := range []struct{ name, root, wheel, state, refused string }{
		{name: "component", root: foreign, wheel: ownWheel, state: state, refused: "component root"},
		{name: "wheels", root: ownRoot, wheel: foreign, state: state, refused: "wheel input"},
		{name: "state", root: ownRoot, wheel: ownWheel, state: filepath.Join(foreign, "state"), refused: "provider state"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var out, failure bytes.Buffer
			if code := run(setupInstallArgs(tc.root, inputs, tc.wheel, tc.state), &out, &failure, noEnv); code != 1 || out.Len() != 0 || !strings.Contains(failure.String(), tc.refused+": folder is outside this account's OA roots") {
				t.Fatalf("foreign install = %d, stdout %q, stderr %q", code, out.String(), failure.String())
			}
			if _, err := os.Stat(tc.state); !errors.Is(err, os.ErrNotExist) {
				t.Fatalf("refused install created provider state: %v", err)
			}
		})
	}
}

func TestSetupInstallAdmitsOwnPanelFolders(t *testing.T) {
	_, root, inputs, state := setupInstallFixture(t)
	wheel := filepath.Join(inputs, "wheels")
	user, err := windows.GetCurrentProcessToken().GetTokenUser()
	if err != nil {
		t.Fatal(err)
	}
	nested := filepath.Join(wheel, "nested")
	component := torch.Component{Root: root}
	lib := filepath.Join(inputs, "python", "Lib")
	excluded := filepath.Join(lib, "site-packages")
	for _, path := range []string{nested, component.EngineDir(), component.Venv(), filepath.Dir(component.SitePackages()),
		component.SitePackages(), lib, excluded} {
		makeSetupInstallEntry(t, path, user.User.Sid, true)
	}
	makeSetupInstallEntry(t, filepath.Join(nested, "fixture.whl"), user.User.Sid, false)
	makeSetupInstallEntry(t, filepath.Join(component.SitePackages(), "existing.txt"), user.User.Sid, false)
	makeSetupInstallEntry(t, filepath.Join(lib, "copied.txt"), user.User.Sid, false)
	makeSetupInstallEntry(t, component.Manifest()+".lock", user.User.Sid, false)
	// This Python folder belongs to the separate install, outside the base copy.
	setSetupInstallDACL(t, excluded, user.User.Sid.String(), "(A;;0x2;;;BU)")
	sd, err := windows.GetNamedSecurityInfo(wheel, windows.SE_FILE_OBJECT, windows.DACL_SECURITY_INFORMATION)
	if err != nil {
		t.Fatal(err)
	}
	control, _, err := sd.Control()
	if err != nil || control&windows.SE_DACL_PROTECTED != 0 {
		t.Fatalf("the Panel-like input did not inherit its DACL: %v %v", control, err)
	}
	calls := 0
	existingState := false
	installSetupComponent = func(_ context.Context, options torch.ComponentInstall) error {
		calls++
		if options.Root != root || options.PythonHome != filepath.Join(inputs, "python") ||
			!slices.Equal(options.Wheels, []string{wheel}) || options.State != filepath.Join(state, "torch") ||
			options.Source != filepath.Join(inputs, "source", "infer") || options.Compile {
			t.Fatalf("install received wrong ownership inputs: %+v", options)
		}
		_, err := os.Stat(state)
		if existingState && err != nil || !existingState && !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("CLI changed state before the component installer: %v", err)
		}
		return nil
	}
	var out, failure bytes.Buffer
	if code := run(setupInstallArgs(root, inputs, wheel, state), &out, &failure, noEnv); code != 0 || calls != 1 || !strings.Contains(out.String(), "installed;") || failure.Len() != 0 {
		t.Fatalf("own install = %d, calls %d, stdout %q, stderr %q", code, calls, out.String(), failure.String())
	}
	stateRoot := filepath.Join(state, "torch")
	engine, cache := filepath.Join(stateRoot, "engine"), filepath.Join(stateRoot, "cache")
	for _, path := range []string{filepath.Dir(state), state, stateRoot, engine, cache} {
		makeSetupInstallEntry(t, path, user.User.Sid, true)
	}
	const fixtureContainer = "S-1-15-2-71-72-73-74-75-76-77"
	setSetupInstallDACL(t, engine, user.User.Sid.String(), "(A;OICI;0x1200a9;;;"+fixtureContainer+")")
	setSetupInstallDACL(t, cache, user.User.Sid.String(), "(A;OICI;0x1301bf;;;"+fixtureContainer+")")
	existingState = true
	out.Reset()
	failure.Reset()
	if code := run(setupInstallArgs(root, inputs, wheel, state), &out, &failure, noEnv); code != 0 || calls != 2 || failure.Len() != 0 {
		t.Fatalf("own retry = %d, calls %d, stdout %q, stderr %q", code, calls, out.String(), failure.String())
	}
}

func TestSetupInstallRefusesForeignCreationInsideOwnRoot(t *testing.T) {
	for _, tc := range []struct{ name, ace string }{
		{name: "add-entry", ace: "(A;;0x2;;;BU)"},
		{name: "inherit-only-write", ace: "(A;OICIIO;0x4;;;BU)"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, root, inputs, state := setupInstallFixture(t)
			wheel := filepath.Join(inputs, "wheels")
			user, err := windows.GetCurrentProcessToken().GetTokenUser()
			if err != nil {
				t.Fatal(err)
			}
			setSetupInstallDACL(t, wheel, user.User.Sid.String(), tc.ace)
			var out, failure bytes.Buffer
			if code := run(setupInstallArgs(root, inputs, wheel, state), &out, &failure, noEnv); code != 1 || out.Len() != 0 || !strings.Contains(failure.String(), "wheel input: another principal can change this installation path or its children") {
				t.Fatalf("mutable wheel root = %d, stdout %q, stderr %q", code, out.String(), failure.String())
			}
			if _, err := os.Stat(state); !errors.Is(err, os.ErrNotExist) {
				t.Fatalf("denied install created provider state: %v", err)
			}
		})
	}
}

func TestSetupInstallRefusesForeignWritableExistingChildren(t *testing.T) {
	for _, name := range []string{"wheel directory", "wheel file", "venv directory", "venv file", "Python Lib file", "Python DLL file", "sandbox lock"} {
		t.Run(name, func(t *testing.T) {
			_, root, inputs, state := setupInstallFixture(t)
			wheel := filepath.Join(inputs, "wheels")
			user, err := windows.GetCurrentProcessToken().GetTokenUser()
			if err != nil {
				t.Fatal(err)
			}
			nested := filepath.Join(wheel, "nested")
			component := torch.Component{Root: root}
			python := filepath.Join(inputs, "python")
			lib, dlls := filepath.Join(python, "Lib"), filepath.Join(python, "DLLs")
			for _, path := range []string{nested, component.EngineDir(), component.Venv(), lib, dlls} {
				makeSetupInstallEntry(t, path, user.User.Sid, true)
			}
			wheelFile := filepath.Join(nested, "fixture.whl")
			venvFile := filepath.Join(component.Venv(), "pyvenv.cfg")
			libFile, dllFile := filepath.Join(lib, "copied.txt"), filepath.Join(dlls, "copied.pyd")
			lock := component.Manifest() + ".lock"
			for _, path := range []string{wheelFile, venvFile, libFile, dllFile, lock} {
				makeSetupInstallEntry(t, path, user.User.Sid, false)
			}
			choices := map[string]string{
				"wheel directory": nested, "wheel file": wheelFile,
				"venv directory": component.Venv(), "venv file": venvFile,
				"Python Lib file": libFile, "Python DLL file": dllFile, "sandbox lock": lock,
			}
			changed := choices[name]
			setSetupInstallDACL(t, changed, user.User.Sid.String(), "(A;;0x2;;;BU)")
			var out, failure bytes.Buffer
			if code := run(setupInstallArgs(root, inputs, wheel, state), &out, &failure, noEnv); code != 1 || out.Len() != 0 || !strings.Contains(failure.String(), "another principal can change this installation path or its children") ||
				!strings.Contains(failure.String(), changed) {
				t.Fatalf("mutable descendant = %d, stdout %q, stderr %q", code, out.String(), failure.String())
			}
			if _, err := os.Stat(state); !errors.Is(err, os.ErrNotExist) {
				t.Fatalf("denied install created provider state: %v", err)
			}
		})
	}
}
