package torch

import (
	"os"
	"path/filepath"
	"runtime"
	"testing"

	engine "github.com/openabstractions/abstraction-provider-kit/go/abstraction/provider/engine"
)

// TestPackageManifestStatesTheComponent decodes the package's oa-engine.json
// with the provider kit's reader and checks its target family, launcher pin
// and named folders against the reviewed runtime and the component layout.
func TestPackageManifestStatesTheComponent(t *testing.T) {
	if runtime.GOOS != "windows" {
		t.Skip("the committed package manifest is the Windows x64 build")
	}
	raw, err := os.ReadFile(filepath.Join("..", "..", "package", "oa-engine.json"))
	if err != nil {
		t.Fatal(err)
	}
	m, err := engine.Decode(raw)
	if err != nil {
		t.Fatal(err)
	}
	if len(m.Builds) != 1 || len(m.Builds[0].Targets) != 1 || m.Builds[0].Targets[0] != TargetFamily() {
		t.Fatalf("builds %+v; the reviewed stack targets %s", m.Builds, TargetFamily())
	}
	root := t.TempDir()
	c := Component{Root: root}
	launcher := m.Builds[0].Files[0]
	if filepath.Join(root, filepath.FromSlash(launcher.Path)) != c.Python() || launcher.SHA256 != reviewedTorchRuntime.Python.SHA256 ||
		launcher.Size != reviewedTorchRuntime.Python.Size {
		t.Fatalf("launcher %+v; the component runs %s", launcher, c.Python())
	}
	for name, want := range map[string]string{"site-packages": c.SitePackages(), "sandbox-manifest": c.Manifest()} {
		if got := filepath.Join(root, filepath.FromSlash(m.Folders[name])); got != want {
			t.Errorf("folder %s is %s; the component's is %s", name, got, want)
		}
	}
}
