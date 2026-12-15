package models

import (
	"fmt"
	"strings"
)

// languageCodes are the language codes Whisper accepts (faster-whisper 1.2.1).
var languageCodes = func() map[string]bool {
	codes := map[string]bool{}
	for _, code := range strings.Fields(`af am ar as az ba be bg bn bo br bs ca cs cy da de el en es et eu fa fi fo fr
		gl gu ha haw he hi hr ht hu hy id is it ja jw ka kk km kn ko la lb ln lo lt lv mg mi mk ml mn mr ms mt my ne nl nn
		no oc pa pl ps pt ro ru sa sd si sk sl sn so sq sr su sv sw ta te tg th tk tl tr tt uk ur uz vi yi yo zh yue`) {
		codes[code] = true
	}
	return codes
}()

// NormalizeLanguage validates and normalizes the language of an audio upload.
// An empty value means the language is detected; any code Whisper does not
// accept is rejected.
func NormalizeLanguage(language string) (string, error) {
	normalized := strings.ToLower(strings.TrimSpace(language))
	if normalized == "" || languageCodes[normalized] {
		return normalized, nil
	}
	return "", fmt.Errorf("invalid language %q (use a language code such as es, ru or zh)", language)
}
