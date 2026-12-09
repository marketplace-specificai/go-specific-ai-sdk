package harness

import (
	"encoding/json"
	"fmt"
	"regexp"
	"strings"
	"unicode"
)

// A port of optuneutils.trajectory_generation.observation_processing; keep the two in step.

// ws and word are Python's Unicode \s and \w, which Go's ASCII-only classes are not.
const (
	ws   = `[\t-\r\x1c-\x1f\x{85}\p{Z}]`
	word = `[\p{L}\p{N}_]`
)

func pyRegexp(pattern string) *regexp.Regexp {
	return regexp.MustCompile(strings.NewReplacer(`\s`, ws, `\w`, word).Replace(pattern))
}

const truncationMarker = "\n...(truncated)...\n"

// truncateObservation keeps at most budget characters, head and tail.
func truncateObservation(text string, budget int) string {
	if pyLen(text) <= budget {
		return text
	}
	keep := budget - pyLen(truncationMarker)
	if keep <= 0 {
		return pySlice(text, 0, budget)
	}
	tail := keep / 2
	head := keep - tail
	r := []rune(text)
	out := string(r[:head]) + truncationMarker
	if tail > 0 {
		out += string(r[len(r)-tail:])
	}
	return out
}

type errorCategory string

const (
	errNotFound         errorCategory = "not_found"
	errInvalidValue     errorCategory = "invalid_value"
	errTimeout          errorCategory = "timeout"
	errPermissionDenied errorCategory = "permission_denied"
	errUnknown          errorCategory = "unknown_error"
)

var errorPatterns = []struct {
	re       *regexp.Regexp
	category errorCategory
}{
	{pyRegexp(`not\s*found|no\s+\w+\s+found|no\s+(?:results?|match|record|entry)`), errNotFound},
	{pyRegexp(`invalid|not\s+(?:a\s+)?valid|not\s+(?:an?\s+)?accepted|unrecognized|unknown\s+value`), errInvalidValue},
	{pyRegexp(`timeout|timed?\s*out|connection\s*(?:refused|reset|error)|unreachable`), errTimeout},
	{pyRegexp(`permission\s*denied|forbidden|unauthorized|access\s*denied|not\s+allowed`), errPermissionDenied},
}

func classifyError(observation string) errorCategory {
	if !strings.HasPrefix(observation, "ERROR:") {
		return ""
	}
	lower := strings.ToLower(observation)
	for _, p := range errorPatterns {
		if p.re.MatchString(lower) {
			return p.category
		}
	}
	return errUnknown
}

// toolSchemaIndex holds the enum values of each tool parameter, as strings.
type toolSchemaIndex map[string]map[string][]string

func indexSchemas(schemas []json.RawMessage) toolSchemaIndex {
	index := toolSchemaIndex{}
	for _, raw := range schemas {
		parsed, err := parseJSON(string(raw))
		if err != nil {
			continue
		}
		fn, _ := objectField(parsed, "function").(*object)
		name, _ := objectField(fn, "name").(string)
		if name == "" || index[name] != nil {
			continue
		}
		params := map[string][]string{}
		props, _ := objectField(objectField(fn, "parameters"), "properties").(*object)
		if props != nil {
			for _, param := range props.keys {
				enum, _ := objectField(props.vals[param], "enum").([]any)
				if len(enum) == 0 {
					continue
				}
				values := make([]string, len(enum))
				for i, v := range enum {
					values[i] = pyStr(v)
				}
				params[param] = values
			}
		}
		index[name] = params
	}
	return index
}

func objectField(v any, key string) any {
	obj, ok := v.(*object)
	if !ok || obj == nil {
		return nil
	}
	val, _ := obj.get(key)
	return val
}

func contains(values []string, s string) bool {
	for _, v := range values {
		if v == s {
			return true
		}
	}
	return false
}

func quoteAll(values []string) string {
	quoted := make([]string, len(values))
	for i, v := range values {
		quoted[i] = "'" + v + "'"
	}
	return strings.Join(quoted, ", ")
}

var leadingArticle = pyRegexp(`^(?:the|a|an)\s+`)

func lowerRunes(s string) []rune {
	r := []rune(s)
	for i, c := range r {
		r[i] = unicode.ToLower(c)
	}
	return r
}

// originalCasing returns the span of obs whose lower-cased form is needle.
func originalCasing(obs string, needle string) (string, bool) {
	obsLower := string(lowerRunes(obs))
	byteIndex := strings.Index(obsLower, needle)
	if byteIndex < 0 {
		return "", false
	}
	start := pyLen(obsLower[:byteIndex])
	return pySlice(obs, start, start+pyLen(needle)), true
}

// findValueInPriorObservations returns the casing of value as a prior observation wrote it.
func findValueInPriorObservations(value string, prior []string) (string, bool) {
	valueLower := pyStrip(string(lowerRunes(value)))
	if valueLower == "" {
		return "", false
	}
	stripped := leadingArticle.ReplaceAllString(valueLower, "")
	for i := len(prior) - 1; i >= 0; i-- {
		if match, ok := originalCasing(prior[i], valueLower); ok {
			return match, true
		}
		if stripped != valueLower {
			if match, ok := originalCasing(prior[i], stripped); ok {
				return match, true
			}
		}
	}
	return "", false
}

func buildRecoveryNudge(category errorCategory, toolName string, arguments *object, index toolSchemaIndex, prior []string) string {
	switch category {
	case errTimeout:
		return "[ERROR_TYPE] timeout\n" +
			"[CONTEXT] The tool call timed out.\n" +
			"[DIRECTIVE] Retry the call, or try with different arguments."
	case errPermissionDenied:
		return "[ERROR_TYPE] permission_denied\n" +
			"[CONTEXT] Permission was denied for this tool call.\n" +
			"[DIRECTIVE] This tool may not be available for this operation. " +
			"Try a different approach."
	}
	var contextParts, directiveParts []string
	for _, param := range arguments.keys {
		value := pyStr(arguments.vals[param])
		enum := index[toolName][param]
		if len(enum) > 0 && !contains(enum, value) {
			contextParts = append(contextParts, fmt.Sprintf("Parameter `%s` received '%s' which is not accepted.", param, value))
			directiveParts = append(directiveParts, fmt.Sprintf("Valid values for `%s`: %s.", param, quoteAll(enum)))
			continue
		}
		if len(prior) > 0 {
			if match, ok := findValueInPriorObservations(value, prior); ok && match != value {
				contextParts = append(contextParts, fmt.Sprintf("You used '%s' but a prior result had '%s'.", value, match))
				directiveParts = append(directiveParts, fmt.Sprintf("Retry with the exact value '%s'.", match))
			}
		}
	}
	if len(contextParts) == 0 {
		return ""
	}
	return fmt.Sprintf("[ERROR_TYPE] %s\n[CONTEXT] %s\n[DIRECTIVE] %s",
		category, strings.Join(contextParts, " "), strings.Join(directiveParts, " "))
}

// simplifyObservation flattens a JSON observation into short "key: value" lines; other text is only truncated.
func simplifyObservation(observation string, maxChars int) string {
	if strings.HasPrefix(observation, "ERROR:") {
		return observation
	}
	data, err := parseJSON(observation)
	if err != nil {
		if pyLen(observation) <= maxChars {
			return observation
		}
		return truncateObservation(observation, maxChars)
	}
	summary := simplifyJSON(data, maxChars)
	if pyLen(summary) > maxChars {
		return truncateObservation(summary, maxChars)
	}
	return summary
}

func simplifyJSON(data any, maxChars int) string {
	switch t := data.(type) {
	case *object:
		if len(t.keys) == 1 {
			if results, ok := t.vals["results"].([]any); ok {
				return simplifyResultsList(results, maxChars)
			}
			if result, ok := t.vals["result"].(*object); ok {
				return simplifySingleResult(result)
			}
		}
		return simplifySingleResult(t)
	case []any:
		return simplifyResultsList(t, maxChars)
	}
	return pySlice(pyStr(data), 0, maxChars)
}

func simplifySingleResult(result *object) string {
	if len(result.keys) == 0 {
		return "(empty result)"
	}
	parts := make([]string, len(result.keys))
	for i, key := range result.keys {
		switch value := result.vals[key].(type) {
		case *object, []any:
			parts[i] = key + ": " + pyDumps(value, false, false)
		default:
			parts[i] = key + ": " + pyStr(value)
		}
	}
	return strings.Join(parts, ", ")
}

func simplifyResultsList(results []any, maxChars int) string {
	if len(results) == 0 {
		return "No results found."
	}
	lines := []string{fmt.Sprintf("Found %d result(s):", len(results))}
	for _, item := range results {
		if obj, ok := item.(*object); ok {
			lines = append(lines, "  - "+simplifySingleResult(obj))
		} else {
			lines = append(lines, "  - "+pyStr(item))
		}
	}
	summary := strings.Join(lines, "\n")
	if pyLen(summary) > maxChars {
		return truncateObservation(summary, maxChars)
	}
	return summary
}

var emptyPatterns = []*regexp.Regexp{
	pyRegexp(`no\s+results?\s+found`),
	// Python's (?:^|\b)0: a 0 at the start or after a non-word character.
	pyRegexp(`(?:^|[^\p{L}\p{N}_])0\s+results?`),
	pyRegexp(`empty\s+(?:response|result|set|list)`),
	pyRegexp(`nothing\s+(?:found|matched|returned)`),
}

// isEmptyObservation: a successful observation with no results.
func isEmptyObservation(observation string) bool {
	if strings.HasPrefix(observation, "ERROR:") {
		return false
	}
	stripped := pyStrip(observation)
	if stripped == "" || stripped == "(no output)" {
		return true
	}
	if data, err := parseJSON(observation); err == nil {
		switch t := data.(type) {
		case []any:
			return len(t) == 0
		case *object:
			foundContainer := false
			for _, key := range []string{"results", "result", "data", "items"} {
				if list, ok := t.vals[key].([]any); ok {
					foundContainer = true
					if len(list) > 0 {
						return false
					}
				}
			}
			if foundContainer {
				return true
			}
		}
	}
	lower := strings.ToLower(stripped)
	for _, p := range emptyPatterns {
		if p.MatchString(lower) {
			return true
		}
	}
	return false
}

func buildEmptyResultNudge(toolName string, arguments *object, index toolSchemaIndex, prior []string) string {
	var contextParts, directiveParts []string
	for _, param := range arguments.keys {
		value := pyStr(arguments.vals[param])
		enum := index[toolName][param]
		if len(enum) > 0 && !contains(enum, value) {
			contextParts = append(contextParts, fmt.Sprintf("Parameter `%s` = '%s' is not in the accepted set.", param, value))
			directiveParts = append(directiveParts, fmt.Sprintf("Valid values for `%s`: %s.", param, quoteAll(enum)))
		} else if len(prior) > 0 {
			if match, ok := findValueInPriorObservations(value, prior); ok && match != value {
				contextParts = append(contextParts, fmt.Sprintf("A prior result had '%s', you used '%s'.", match, value))
				directiveParts = append(directiveParts, fmt.Sprintf("Retry with '%s'.", match))
			}
		}
	}
	if len(contextParts) == 0 {
		return ""
	}
	return "[OBSERVATION] The tool returned no results.\n" +
		"[CONTEXT] " + strings.Join(contextParts, " ") + "\n" +
		"[DIRECTIVE] " + strings.Join(directiveParts, " ")
}

// autoCorrectArguments fixes unambiguous enum casing ('Italian' to 'italian'); nil when nothing changed.
func autoCorrectArguments(toolName string, arguments *object, index toolSchemaIndex) *object {
	corrected := arguments.clone()
	changed := false
	for _, param := range arguments.keys {
		value := pyStr(arguments.vals[param])
		enum := index[toolName][param]
		if len(enum) == 0 || contains(enum, value) {
			continue
		}
		var matches []string
		for _, v := range enum {
			if strings.ToLower(v) == strings.ToLower(value) {
				matches = append(matches, v)
			}
		}
		if len(matches) == 1 {
			corrected.set(param, matches[0])
			changed = true
		}
	}
	if !changed {
		return nil
	}
	return corrected
}
