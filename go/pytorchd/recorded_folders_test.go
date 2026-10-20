package pytorchd

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"

	"github.com/openabstractions/abstraction-storage/go/layout"
)

// A recorded 0.9.0 line keeps pytorchd's 0.9.0 folders: a line without
// --state keeps providers\pytorch even when Setup's state and component
// folders lie in the same account.
func TestRecordedLinesWithoutStateKeepProvidersPytorch(t *testing.T) {
	if runtime.GOOS != "windows" {
		t.Skip("the account data folder is redirected through LOCALAPPDATA")
	}
	t.Setenv("OA_TEST_ALLOW_INSTALLED_RUNTIME", "")
	data := t.TempDir()
	t.Setenv("LOCALAPPDATA", data)
	setupState := filepath.Join(data, "OA", "p", "pt")
	root := filepath.Join(data, "OA", "e", "pt", "2026.12.1", "c")
	for _, folder := range []string{setupState, root} {
		if err := os.MkdirAll(folder, 0o700); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(filepath.Join(root, "sandbox.json"), []byte("{}"), 0o600); err != nil {
		t.Fatal(err)
	}
	providers, err := layout.DefaultProviderStateRoot()
	if err != nil || !strings.HasPrefix(providers, data) {
		t.Fatalf("the provider state root %q is outside the test's account: %v", providers, err)
	}
	self, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(filepath.Join("testdata", "declare-090.golden.json"))
	if err != nil {
		t.Fatal(err)
	}
	var rows []struct {
		Input     struct{ Name string }
		Arguments []string
	}
	if err := json.Unmarshal(raw, &rows); err != nil {
		t.Fatal(err)
	}
	tested := 0
	for _, row := range rows {
		if slices.Contains(row.Arguments, "--state") {
			continue
		}
		tested++
		dir := t.TempDir()
		args := []string{}
		for i := 0; i < len(row.Arguments); i++ {
			switch arg := row.Arguments[i]; {
			case arg == "{endpoint}":
				args = append(args, filepath.Join(dir, "torch.sock"))
			case arg == "--runtime-program" || arg == "--resource-endpoint":
				i++
			default:
				args = append(args, arg)
			}
		}
		args = append(args, "--runtime-program", self, "--resource-endpoint", "test-leases")
		var out, errs bytes.Buffer
		status := run(args, &out, &errs, func(string) string { return "" })
		// The start goes past its state folder and stops where it needs the
		// starting runtime.
		if status != 1 || strings.Contains(errs.String(), "resource endpoint:") {
			t.Fatalf("%s: %q exited %d: %s", row.Input.Name, args, status, errs.String())
		}
		if info, err := os.Stat(filepath.Join(providers, "pytorch")); err != nil || !info.IsDir() {
			t.Fatalf("%s: providers\\pytorch was not its state: %v", row.Input.Name, err)
		}
		if entries, _ := os.ReadDir(setupState); len(entries) != 0 {
			t.Fatalf("%s: the line took Setup's state folder", row.Input.Name)
		}
		if err := os.RemoveAll(filepath.Join(providers, "pytorch")); err != nil {
			t.Fatal(err)
		}
	}
	if tested == 0 {
		t.Fatal("no golden line without --state")
	}
}
