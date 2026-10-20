package torch

import (
	"bytes"
	"encoding/json"
	"github.com/openabstractions/abstraction-provider-kit/go/modeloffers"
	"os"
	"strings"
	"testing"

	"github.com/openabstractions/abstraction-facade/go/abstraction/facade/registration"
)

// setsNotOffered are the runnable sets the package names without offering
// them: model_sets.json carries their files for the core's keep pins and
// recipes, beside models.json, which earlier cores read strictly.
var setsNotOffered = []TorchModelSet{HummingbirdXTI2VTorch}

// setFileAddress is the address the table records for f: the file at its
// pinned revision when the table names its published path, else the
// publisher's repository.
func setFileAddress(f VideoModelFile) string {
	if f.SourcePath == "" {
		return f.Source
	}
	return f.Source + "/resolve/" + f.Revision + "/" + f.SourcePath
}

// modelSetsDocument is model_sets.json as the sets not offered write it.
func modelSetsDocument() ([]byte, error) {
	type artifact struct {
		Digest string `json:"digest"`
		Size   int64  `json:"size"`
	}
	type source struct {
		Scheme  string `json:"scheme"`
		Locator string `json:"locator"`
	}
	type file struct {
		Role     string   `json:"role"`
		Name     string   `json:"name"`
		Artifact artifact `json:"artifact"`
		Sources  []source `json:"sources"`
	}
	type set struct {
		Model      string   `json:"model"`
		Title      string   `json:"title"`
		Engine     string   `json:"engine"`
		Modalities []string `json:"modalities"`
		License    string   `json:"license"`
		Files      []file   `json:"files"`
	}
	type details struct {
		Model     string   `json:"model"`
		Engine    string   `json:"engine"`
		FilePaths []string `json:"file_paths"`
	}
	var doc struct {
		Offers  []set     `json:"offers"`
		Details []details `json:"details"`
	}
	for _, s := range setsNotOffered {
		entry := set{Model: s.Name, Title: s.Name, Engine: "pytorch", Modalities: []string{s.Profile}, License: s.UsePolicy.License}
		paths := details{Model: s.Name, Engine: "pytorch"}
		for _, f := range s.Files {
			entry.Files = append(entry.Files, file{Role: f.Role, Name: f.Name, Artifact: artifact{"sha256:" + f.SHA256, f.Size},
				Sources: []source{{"https", setFileAddress(f)}}})
			paths.FilePaths = append(paths.FilePaths, f.Locators[len(f.Locators)-1])
		}
		doc.Offers = append(doc.Offers, entry)
		doc.Details = append(doc.Details, paths)
	}
	out, err := json.MarshalIndent(doc, "", "  ")
	return append(out, '\n'), err
}

// TestModelSetsFileMatchesRunnableSets keeps model_sets.json equal to the
// sets the engine runs and does not offer; OA_WRITE_MODEL_SETS=1 rewrites it.
func TestModelSetsFileMatchesRunnableSets(t *testing.T) {
	want, err := modelSetsDocument()
	if err != nil {
		t.Fatal(err)
	}
	if os.Getenv("OA_WRITE_MODEL_SETS") == "1" {
		if err := os.WriteFile("model_sets.json", want, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	got, err := os.ReadFile("model_sets.json")
	if err != nil || !bytes.Equal(got, want) {
		t.Fatalf("model_sets.json differs from the runnable sets not offered (%v); rerun with OA_WRITE_MODEL_SETS=1", err)
	}
	if _, err := registration.DecodeModelOffers(got); err != nil {
		t.Fatalf("model_sets.json does not read as offers: %v", err)
	}
	doc, _ := modeloffers.Decode(got)
	for i, s := range setsNotOffered {
		for j, f := range s.Files {
			declared := doc.Offers[i].Files[j]
			if len(declared.Sources) != 1 || declared.Sources[0].Locator != setFileAddress(f) || !strings.HasPrefix(f.Source, "https://") {
				t.Fatalf("%s file %s: address %+v, the table records %q", s.Name, f.Name, declared.Sources, setFileAddress(f))
			}
		}
	}
	offered, _ := modeloffers.DecodeFiles(imageOffersJSON, imageOfferDetailsJSON)
	for _, o := range offered.Offers {
		for _, s := range setsNotOffered {
			if o.Model == s.Name {
				t.Fatalf("%s is both offered and not offered", s.Name)
			}
		}
	}
}
