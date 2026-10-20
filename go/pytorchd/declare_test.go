package pytorchd

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	registration "github.com/openabstractions/abstraction-facade/go/abstraction/facade/registration"
)

// declare writes, through the typed input of `provider add -`, the
// registration 0.9.0's models host wrote for the same choices: the golden
// file holds 0.9.0's pytorchArguments output captured before its deletion.
// A refused engine check reaches no runtime.
func TestDeclareWritesThroughProviderAdd(t *testing.T) {
	raw, err := os.ReadFile(filepath.Join("testdata", "declare-090.golden.json"))
	if err != nil {
		t.Fatal(err)
	}
	var rows []struct {
		Input struct {
			Name, Program, Resource, Card, State, Python, Source, VideoModel, ImageModel string
			Options, Passthrough, Runtime                                                []string
		}
		Name, Program, Endpoint                 string
		Arguments, Contracts, Resources, Models []string
	}
	if err := json.Unmarshal(raw, &rows); err != nil {
		t.Fatal(err)
	}
	for _, row := range rows {
		in := row.Input
		c := declareChoices{python: in.Python, source: in.Source, videoModel: in.VideoModel, imageModel: in.ImageModel, options: in.Options,
			card: in.Card, resourceEndpoint: in.Resource, state: in.State, runtimePrograms: in.Runtime, passthrough: in.Passthrough}
		if c.card == "" {
			c.card = "0"
		}
		encoded := c.spec(in.Program)
		spec, err := registration.DecodeRegistrationSpec(registration.EncodeRegistrationSpec(&encoded))
		if err != nil {
			t.Fatalf("%s: provider add - cannot read the spec: %v", in.Name, err)
		}
		if len(spec.Providers) != 1 || !strings.EqualFold(spec.Program, row.Program) {
			t.Fatalf("%s: %+v", in.Name, spec)
		}
		f := spec.Providers[0]
		var resources, models []string
		for _, r := range row.Resources {
			if !strings.HasPrefix(r, "profile:") {
				resources = append(resources, r)
			}
		}
		for _, m := range f.Models {
			models = append(models, m.Modality+":"+m.Model)
		}
		if f.Name != row.Name || f.Endpoint != row.Endpoint || !slices.Equal(f.Arguments, row.Arguments) || !slices.Equal(f.Services, row.Contracts) ||
			!slices.Equal(f.Resources, resources) || !slices.Equal(models, row.Models) {
			t.Fatalf("%s: declared %+v\nwant arguments %q contracts %q resources %q models %q", in.Name, f, row.Arguments, row.Contracts, resources, row.Models)
		}
	}

	saved := registerWithRuntime
	defer func() { registerWithRuntime = saved }()
	called := false
	registerWithRuntime = func(context.Context, string, string, []byte, io.Writer, io.Writer) error { called = true; return nil }
	var stderr bytes.Buffer
	python := filepath.Join(t.TempDir(), "python.exe")
	code := run([]string{"declare", "--python", python, "--image-model", "flux2-klein-4b", "--state", t.TempDir()}, io.Discard, &stderr, func(string) string { return "" })
	if code == 0 || called || !strings.Contains(stderr.String(), "the engine for flux2-klein-4b is refused") {
		t.Fatalf("a refused engine check: exit %d, runtime called %v, said %q", code, called, stderr.String())
	}
	if code := run([]string{"declare", "--python", python}, io.Discard, &stderr, func(string) string { return "" }); code != 2 || called {
		t.Fatalf("no set named: exit %d", code)
	}
}

// Each 0.9.0 recorded line starts pytorchd serve through its own argument
// parsing and set reading, with the runtime's {endpoint} filled in and this
// test as the trusted runtime. It stops only where it needs the starting
// runtime: the resource service, or the runtime leaf a line that names its
// own lease endpoint asks for next.
func TestRecordedLinesStartUpToTheResourceService(t *testing.T) {
	t.Setenv("OA_TEST_ALLOW_INSTALLED_RUNTIME", "")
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
	for _, row := range rows {
		dir := t.TempDir()
		var args []string
		for i := 0; i < len(row.Arguments); i++ {
			switch arg := row.Arguments[i]; {
			case arg == "{endpoint}":
				args = append(args, filepath.Join(dir, "torch.sock"))
			case arg == "--runtime-program":
				args = append(args, arg, self)
				i++
			case arg == "--state":
				args = append(args, arg, filepath.Join(dir, "state"))
				i++
			default:
				args = append(args, arg)
			}
		}
		var out, errs bytes.Buffer
		status := run(args, &out, &errs, func(string) string { return "" })
		if said := errs.String(); status != 1 || !strings.Contains(said, "resource endpoint:") && !strings.Contains(said, "no runtime leaf was handed to this process") {
			t.Fatalf("%s: %q exited %d: %s", row.Input.Name, args, status, errs.String())
		}
	}
}

// Without --python or --root declare uses the one installed engine folder
// and names it on the line; with none or more than one it ends with one
// sentence that names --root and reaches no runtime.
func TestDeclareNeedsOneInstalledRoot(t *testing.T) {
	savedRoots, savedRegister := installedRoots, registerWithRuntime
	t.Cleanup(func() { installedRoots, registerWithRuntime = savedRoots, savedRegister })
	called := false
	registerWithRuntime = func(context.Context, string, string, []byte, io.Writer, io.Writer) error { called = true; return nil }
	for _, roots := range [][]string{nil, {filepath.Join(t.TempDir(), "a"), filepath.Join(t.TempDir(), "b")}} {
		installedRoots = func() []string { return roots }
		var stderr bytes.Buffer
		code := run([]string{"declare", "--image-model", "flux2-klein-4b"}, io.Discard, &stderr, func(string) string { return "" })
		if said := strings.TrimSpace(stderr.String()); code != 2 || called || !strings.Contains(said, "--root") || strings.Count(said, "\n") != 0 {
			t.Fatalf("%d roots: exit %d, runtime called %v, said %q", len(roots), code, called, said)
		}
	}
	root := filepath.Join(t.TempDir(), "c")
	c := declareChoices{root: root, imageModel: "flux2-klein-4b", card: "0"}
	if line := c.serveLine(); !slices.Equal(line, []string{"serve", "--endpoint", "{endpoint}", "--resource", "card:0", "--root", root, "--image-model", "flux2-klein-4b"}) {
		t.Fatalf("the line with an installed root %q", line)
	}
}
