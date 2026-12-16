package models

import "testing"

func TestNormalizeLanguage(t *testing.T) {
	tests := []struct {
		name    string
		input   string
		want    string
		wantErr bool
	}{
		{name: "empty means detect", input: "", want: ""},
		{name: "whitespace means detect", input: "   ", want: ""},
		{name: "code passes through", input: "es", want: "es"},
		{name: "case insensitive and trimmed", input: " RU ", want: "ru"},
		{name: "cantonese", input: "yue", want: "yue"},
		{name: "language name rejected", input: "spanish", wantErr: true},
		{name: "region rejected", input: "es-ES", wantErr: true},
		{name: "unknown code rejected", input: "xx", wantErr: true},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := NormalizeLanguage(tc.input)
			if tc.wantErr {
				if err == nil {
					t.Fatalf("NormalizeLanguage(%q) error = nil; want error", tc.input)
				}
				return
			}
			if err != nil {
				t.Fatalf("NormalizeLanguage(%q) unexpected error: %v", tc.input, err)
			}
			if got != tc.want {
				t.Errorf("NormalizeLanguage(%q) = %q; want %q", tc.input, got, tc.want)
			}
		})
	}
}

func TestLanguageCodesMatchWhisper(t *testing.T) {
	if len(languageCodes) != 100 {
		t.Errorf("len(languageCodes) = %d; want 100", len(languageCodes))
	}
}
