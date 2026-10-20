package pytorchd

import (
	"bytes"
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"

	"github.com/openabstractions/abstraction-facade/go-core/childproc"
	registration "github.com/openabstractions/abstraction-facade/go/abstraction/facade/registration"
	identity "github.com/openabstractions/abstraction-identity"
	inference "github.com/openabstractions/abstraction-inference/go"
	"github.com/openabstractions/abstraction-provider-pytorch/go/torch"
	"github.com/openabstractions/abstraction-storage/go/layout"
)

const declareUsage = `pytorchd declare: register this provider with your own Python, sets and options

Usage:
  pytorchd declare [--python PATH | --root DIR] [--source DIR --video-model SET
                   [--video-option N=V]...] [--image-model SET] [--card N]
                   [--resource-endpoint NAME]
                   [--state DIR] [--runtime-program PATH]... [--runtime PATH]
                   [--runtime-endpoint NAME] [-- SERVE-ARGUMENT...]

It checks the engine for each set, then registers pytorchd through
"openabstractions provider add -" under the name pytorch. The serve line is
"serve --endpoint {endpoint}" followed by your choices; words after "--" are
added to it as written. Running it again replaces the registration and keeps
its earlier recipes.

Options:
  --python PATH            the venv's absolute python.exe
  --root DIR               the installed engine folder whose venv runs the
                           sets; without --python or --root, the one
                           installed engine folder
  --source DIR             AMD's Hummingbird-XT infer folder, for a video set
  --video-model SET        the video set to serve (hummingbird-xt-i2v)
  --video-option N=V       one option of the video set; repeatable
  --image-model SET        the image set to serve
  --card N                 the card the sets load into; default 0
  --resource-endpoint NAME where abstraction.resource/leases@1 answers; by
                           default the starting runtime names its own
  --state DIR              this provider's state folder; its default otherwise
  --runtime-program PATH   a runtime program trusted as the caller; repeatable.
                           By default the runtime beside pytorchd
  --runtime PATH           the openabstractions program to register with;
                           default the one beside pytorchd
  --runtime-endpoint NAME  the runtime's endpoint; default the installed one

Exit codes: 0 registered, 1 the engine check or the runtime refused, 2 misuse.
`

// declareName is the declaration name the registration carries, the one
// 0.9.0's models host wrote, so a recorded line is replaced in place.
const declareName = "pytorch"

// declareChoices are a person's own choices for the registration.
type declareChoices struct {
	python, root, source, videoModel, imageModel string
	options                                      []string
	card, resourceEndpoint, state                string
	runtimePrograms, passthrough                 []string
}

// serveLine is the registration's serve line: the package's manifest line,
// then the person's choices in the order 0.9.0 wrote them.
func (c declareChoices) serveLine() []string {
	line := []string{"serve", "--endpoint", "{endpoint}"}
	if c.resourceEndpoint != "" {
		line = append(line, "--resource-endpoint", c.resourceEndpoint)
	}
	line = append(line, "--resource", "card:"+c.card)
	for _, program := range c.runtimePrograms {
		line = append(line, "--runtime-program", program)
	}
	if c.state != "" {
		line = append(line, "--state", c.state)
	}
	if c.root != "" {
		line = append(line, "--root", c.root)
	}
	if c.python != "" {
		line = append(line, "--python", c.python)
	}
	if c.videoModel != "" {
		line = append(line, "--source", c.source, "--video-model", c.videoModel)
		for _, option := range c.options {
			line = append(line, "--video-model-option", option)
		}
	}
	if c.imageModel != "" {
		line = append(line, "--image-model", c.imageModel)
	}
	return append(line, c.passthrough...)
}

// spec is the typed registration of program with these choices.
func (c declareChoices) spec(program string) registration.RegistrationSpec {
	facet := registration.ProviderFacet{Name: declareName, Arguments: c.serveLine(), Endpoint: declareName,
		Guarantees: []string{inference.GuaranteeLocalOnly}, Activation: registration.ActivationOnDemand,
		Resources: []string{"card:" + c.card}, Models: []registration.ScopedModel{}, Services: []string{},
		RequiredExtensions: []registration.RequiredExtension{}, Engines: []registration.EngineFact{}, Recipes: []registration.ModelRecipe{}}
	if c.videoModel != "" {
		facet.Services = append(facet.Services, inference.VideoContract)
		facet.Models = append(facet.Models, registration.ScopedModel{Modality: "video", Model: c.videoModel})
	}
	if c.imageModel != "" {
		facet.Services = append(facet.Services, inference.ImageContract)
		facet.Models = append(facet.Models, registration.ScopedModel{Modality: "image", Model: c.imageModel})
	}
	return registration.RegistrationSpec{Program: identity.NormalizeSubjectProgram(identity.CanonicalProgramPath(filepath.Clean(program))),
		Providers: []registration.ProviderFacet{facet}, Servers: []registration.ServerFacet{}, Remotes: []registration.RemoteFacet{}, Applications: []registration.ApplicationFacet{}}
}

// registerWithRuntime hands the spec to `<runtime> provider add -`. Tests
// replace it.
var registerWithRuntime = func(ctx context.Context, runtimeProgram, endpoint string, spec []byte, stdout, stderr io.Writer) error {
	args := []string{"provider", "add", "-"}
	if endpoint != "" {
		args = append(args, "--endpoint", endpoint)
	}
	add := childproc.Hidden(exec.CommandContext(ctx, runtimeProgram, args...))
	add.Stdin, add.Stdout, add.Stderr = bytes.NewReader(spec), stdout, stderr
	return add.Run()
}

func runDeclare(parent context.Context, args []string, stdout, stderr io.Writer, getenv func(string) string) int {
	if wantsHelp(args) {
		if _, err := io.WriteString(stdout, declareUsage); err != nil {
			return 1
		}
		return 0
	}
	fail := func(code int, format string, a ...any) int {
		//unchecked: CLI output; the process exit code reports the outcome
		fmt.Fprintf(stderr, "pytorchd declare: %s\n", fmt.Sprintf(format, a...))
		return code
	}
	var words []string
	for i, arg := range args {
		if arg == "--" {
			args, words = args[:i], args[i+1:]
			break
		}
	}
	fs := flag.NewFlagSet("declare", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	var c declareChoices
	var options, programs repeated
	fs.StringVar(&c.python, "python", "", "")
	fs.StringVar(&c.root, "root", "", "")
	fs.StringVar(&c.source, "source", "", "")
	fs.StringVar(&c.videoModel, "video-model", "", "")
	fs.Var(&options, "video-option", "")
	fs.StringVar(&c.imageModel, "image-model", "", "")
	fs.StringVar(&c.card, "card", "0", "")
	fs.StringVar(&c.resourceEndpoint, "resource-endpoint", "", "")
	fs.StringVar(&c.state, "state", "", "")
	fs.Var(&programs, "runtime-program", "")
	runtimeProgram := fs.String("runtime", "", "")
	endpoint := fs.String("runtime-endpoint", "", "")
	if err := fs.Parse(args); err != nil {
		return fail(2, "%v; run pytorchd declare --help", err)
	}
	if fs.NArg() != 0 {
		return fail(2, "unexpected arguments %q; serve words go after --", fs.Args())
	}
	c.options, c.runtimePrograms, c.passthrough = options, programs, words
	if n, err := strconv.Atoi(c.card); err != nil || n < 0 || strconv.Itoa(n) != c.card {
		return fail(2, "--card is a card number: 0, 1, ...")
	}
	if c.videoModel == "" && c.imageModel == "" {
		return fail(2, "name --video-model, --image-model or both")
	}
	if c.videoModel == "" && (c.source != "" || len(c.options) > 0) {
		return fail(2, "--source and --video-option go with --video-model")
	}
	for _, path := range []struct{ flag, value string }{{"--python", c.python}, {"--root", c.root}, {"--source", c.source}, {"--state", c.state}, {"--runtime", *runtimeProgram}} {
		if path.value != "" && !filepath.IsAbs(path.value) {
			return fail(2, "%s must be an absolute path", path.flag)
		}
	}
	if c.python == "" && c.root == "" {
		roots := installedRoots()
		if len(roots) != 1 {
			return fail(2, "%d installed engine folders were found; name the one to use with --root, or a venv with --python", len(roots))
		}
		c.root = roots[0]
	}
	self, err := os.Executable()
	if err != nil {
		return fail(1, "%v", err)
	}
	if *runtimeProgram == "" {
		name := "openabstractions"
		if runtime.GOOS == "windows" {
			name += ".exe"
		}
		*runtimeProgram = filepath.Join(filepath.Dir(self), name)
	}
	// The engine check of each set, as serve would start it.
	for _, set := range []string{c.videoModel, c.imageModel} {
		if set == "" {
			continue
		}
		check := []string{"check", "--set", set}
		if c.python != "" {
			check = append(check, "--python", c.python)
		}
		if c.root != "" {
			check = append(check, "--root", c.root)
		}
		if set == c.videoModel && c.source != "" {
			check = append(check, "--source", c.source)
		}
		if c.state != "" {
			check = append(check, "--state", c.state)
		}
		var said strings.Builder
		if code := runEngine(parent, check, io.Discard, &said, getenv); code != 0 {
			first, _, _ := strings.Cut(strings.TrimSpace(said.String()), "\n")
			return fail(code, "the engine for %s is refused: %s", set, strings.TrimPrefix(first, "pytorchd engine check: "))
		}
	}
	spec := c.spec(self)
	encoded := registration.EncodeRegistrationSpec(&spec)
	ctx, stop := commandContext(parent)
	defer stop()
	if err := registerWithRuntime(ctx, *runtimeProgram, *endpoint, encoded, stdout, stderr); err != nil {
		var exit *exec.ExitError
		if errors.As(err, &exit) {
			return 1
		}
		return fail(1, "run %s: %v", *runtimeProgram, err)
	}
	return 0
}

// installedRoots are the engine folders installed in this account that hold
// a sandbox manifest: Setup's component folder of each installed version and
// the folder 0.9.0 installed by default. Tests replace it.
var installedRoots = func() []string {
	var roots []string
	if data, err := layout.AccountData(); err == nil {
		found, _ := filepath.Glob(filepath.Join(data, "OA", "e", "pt", "*", "c", "sandbox.json"))
		for _, manifest := range found {
			roots = append(roots, filepath.Dir(manifest))
		}
	}
	if root, err := torch.DefaultComponentRoot(); err == nil {
		if info, err := os.Stat(filepath.Join(root, "sandbox.json")); err == nil && info.Mode().IsRegular() {
			roots = append(roots, root)
		}
	}
	return roots
}
