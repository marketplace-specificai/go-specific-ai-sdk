package harness

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"sort"
	"strconv"
	"strings"
	"unicode"
	"unicode/utf8"
)

// The model was trained on observations and nudges rendered by Python. These
// helpers reproduce Python's json and str() output for JSON values so the Go
// harness shows the model the same text: key order is kept, integers and floats
// stay distinct, and True, None, 2.0 and ", " separators print as in Python.

// object is a JSON object that keeps its key order, as a Python dict does.
type object struct {
	keys []string
	vals map[string]any
}

func newObject() *object { return &object{vals: map[string]any{}} }

func (o *object) get(key string) (any, bool) {
	v, ok := o.vals[key]
	return v, ok
}

func (o *object) set(key string, v any) {
	if _, ok := o.vals[key]; !ok {
		o.keys = append(o.keys, key)
	}
	o.vals[key] = v
}

func (o *object) clone() *object {
	c := newObject()
	for _, k := range o.keys {
		c.set(k, o.vals[k])
	}
	return c
}

var errTrailingData = errors.New("extra data after JSON value")

// parseJSON parses a whole JSON document (json.loads). Values are nil, bool,
// json.Number, string, []any or *object.
func parseJSON(text string) (any, error) {
	dec := json.NewDecoder(strings.NewReader(text))
	dec.UseNumber()
	v, err := decodeValue(dec)
	if err != nil {
		return nil, err
	}
	if strings.Trim(text[dec.InputOffset():], " \t\n\r") != "" {
		return nil, errTrailingData
	}
	return v, nil
}

// rawDecode parses the JSON value that starts exactly at text[start:] and
// returns it with the offset just past it (json.JSONDecoder.raw_decode).
func rawDecode(text string, start int) (any, int, error) {
	if start >= len(text) || strings.ContainsRune(" \t\n\r", rune(text[start])) {
		return nil, 0, errors.New("no JSON value at offset")
	}
	dec := json.NewDecoder(strings.NewReader(text[start:]))
	dec.UseNumber()
	v, err := decodeValue(dec)
	if err != nil {
		return nil, 0, err
	}
	return v, start + int(dec.InputOffset()), nil
}

func decodeValue(dec *json.Decoder) (any, error) {
	tok, err := dec.Token()
	if err != nil {
		return nil, err
	}
	switch t := tok.(type) {
	case json.Delim:
		switch t {
		case '{':
			obj := newObject()
			for dec.More() {
				keyTok, err := dec.Token()
				if err != nil {
					return nil, err
				}
				key, ok := keyTok.(string)
				if !ok {
					return nil, fmt.Errorf("object key is not a string")
				}
				val, err := decodeValue(dec)
				if err != nil {
					return nil, err
				}
				obj.set(key, val)
			}
			if _, err := dec.Token(); err != nil {
				return nil, err
			}
			return obj, nil
		case '[':
			list := []any{}
			for dec.More() {
				val, err := decodeValue(dec)
				if err != nil {
					return nil, err
				}
				list = append(list, val)
			}
			if _, err := dec.Token(); err != nil {
				return nil, err
			}
			return list, nil
		}
		return nil, fmt.Errorf("unexpected delimiter %v", t)
	default:
		return t, nil
	}
}

// fromPlain converts a value decoded by encoding/json (or built by hand) into
// the ordered form. Map keys are sorted, since a Go map has no order.
func fromPlain(v any) any {
	switch t := v.(type) {
	case map[string]any:
		obj := newObject()
		keys := make([]string, 0, len(t))
		for k := range t {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys {
			obj.set(k, fromPlain(t[k]))
		}
		return obj
	case []any:
		out := make([]any, len(t))
		for i, item := range t {
			out[i] = fromPlain(item)
		}
		return out
	case float64:
		return json.Number(pyFloat(t))
	case int:
		return json.Number(strconv.Itoa(t))
	case int64:
		return json.Number(strconv.FormatInt(t, 10))
	default:
		return v
	}
}

// toPlain converts the ordered form into what encoding/json would have decoded.
func toPlain(v any) any {
	switch t := v.(type) {
	case *object:
		out := make(map[string]any, len(t.keys))
		for _, k := range t.keys {
			out[k] = toPlain(t.vals[k])
		}
		return out
	case []any:
		out := make([]any, len(t))
		for i, item := range t {
			out[i] = toPlain(item)
		}
		return out
	case json.Number:
		f, _ := t.Float64()
		return f
	default:
		return v
	}
}

func isFloatLiteral(n json.Number) bool {
	return strings.ContainsAny(string(n), ".eE")
}

// pyNumber prints a JSON number as Python prints the int or float it parses to.
func pyNumber(n json.Number) string {
	if isFloatLiteral(n) {
		f, err := n.Float64()
		if err != nil {
			return string(n)
		}
		return pyFloat(f)
	}
	s := strings.TrimPrefix(string(n), "-")
	if strings.Trim(s, "0") == "" {
		return "0"
	}
	return string(n)
}

// pyFloat is Python's repr(float).
func pyFloat(f float64) string {
	switch {
	case math.IsNaN(f):
		return "nan"
	case math.IsInf(f, 1):
		return "inf"
	case math.IsInf(f, -1):
		return "-inf"
	}
	sci := strconv.FormatFloat(f, 'e', -1, 64)
	mantissa, expPart, _ := strings.Cut(sci, "e")
	exp, _ := strconv.Atoi(expPart)
	if exp >= -4 && exp < 16 {
		fixed := strconv.FormatFloat(f, 'f', -1, 64)
		if !strings.Contains(fixed, ".") {
			fixed += ".0"
		}
		return fixed
	}
	sign := "+"
	if exp < 0 {
		sign, exp = "-", -exp
	}
	return fmt.Sprintf("%se%s%02d", mantissa, sign, exp)
}

// pyStr is Python's str() of a JSON value: strings as they are, True, None,
// and the repr of containers ({'a': 1}).
func pyStr(v any) string {
	if s, ok := v.(string); ok {
		return s
	}
	return pyRepr(v)
}

func pyRepr(v any) string {
	switch t := v.(type) {
	case nil:
		return "None"
	case bool:
		if t {
			return "True"
		}
		return "False"
	case json.Number:
		return pyNumber(t)
	case string:
		return pyReprString(t)
	case []any:
		parts := make([]string, len(t))
		for i, item := range t {
			parts[i] = pyRepr(item)
		}
		return "[" + strings.Join(parts, ", ") + "]"
	case *object:
		parts := make([]string, len(t.keys))
		for i, k := range t.keys {
			parts[i] = pyReprString(k) + ": " + pyRepr(t.vals[k])
		}
		return "{" + strings.Join(parts, ", ") + "}"
	default:
		return pyRepr(fromPlain(v))
	}
}

func pyReprString(s string) string {
	quote := '\''
	if strings.ContainsRune(s, '\'') && !strings.ContainsRune(s, '"') {
		quote = '"'
	}
	var b strings.Builder
	b.WriteRune(quote)
	for _, r := range s {
		switch {
		case r == quote || r == '\\':
			b.WriteByte('\\')
			b.WriteRune(r)
		case r == '\t':
			b.WriteString(`\t`)
		case r == '\n':
			b.WriteString(`\n`)
		case r == '\r':
			b.WriteString(`\r`)
		case r < ' ' || r == 0x7f:
			fmt.Fprintf(&b, `\x%02x`, r)
		case r < 0x7f || unicode.IsPrint(r):
			b.WriteRune(r)
		case r <= 0xff:
			fmt.Fprintf(&b, `\x%02x`, r)
		case r <= 0xffff:
			fmt.Fprintf(&b, `\u%04x`, r)
		default:
			fmt.Fprintf(&b, `\U%08x`, r)
		}
	}
	b.WriteRune(quote)
	return b.String()
}

// pyDumps is Python's json.dumps(v, ensure_ascii=ensureASCII, sort_keys=sortKeys).
func pyDumps(v any, ensureASCII, sortKeys bool) string {
	var b bytes.Buffer
	writeJSON(&b, v, ensureASCII, sortKeys)
	return b.String()
}

func writeJSON(b *bytes.Buffer, v any, ensureASCII, sortKeys bool) {
	switch t := v.(type) {
	case nil:
		b.WriteString("null")
	case bool:
		if t {
			b.WriteString("true")
		} else {
			b.WriteString("false")
		}
	case json.Number:
		if isFloatLiteral(t) {
			f, _ := t.Float64()
			switch {
			case math.IsNaN(f):
				b.WriteString("NaN")
			case math.IsInf(f, 1):
				b.WriteString("Infinity")
			case math.IsInf(f, -1):
				b.WriteString("-Infinity")
			default:
				b.WriteString(pyFloat(f))
			}
			return
		}
		b.WriteString(pyNumber(t))
	case string:
		writeJSONString(b, t, ensureASCII)
	case []any:
		b.WriteByte('[')
		for i, item := range t {
			if i > 0 {
				b.WriteString(", ")
			}
			writeJSON(b, item, ensureASCII, sortKeys)
		}
		b.WriteByte(']')
	case *object:
		keys := t.keys
		if sortKeys {
			keys = append([]string(nil), keys...)
			sort.Strings(keys)
		}
		b.WriteByte('{')
		for i, k := range keys {
			if i > 0 {
				b.WriteString(", ")
			}
			writeJSONString(b, k, ensureASCII)
			b.WriteString(": ")
			writeJSON(b, t.vals[k], ensureASCII, sortKeys)
		}
		b.WriteByte('}')
	default:
		writeJSON(b, fromPlain(v), ensureASCII, sortKeys)
	}
}

func writeJSONString(b *bytes.Buffer, s string, ensureASCII bool) {
	b.WriteByte('"')
	for _, r := range s {
		switch r {
		case '"':
			b.WriteString(`\"`)
		case '\\':
			b.WriteString(`\\`)
		case '\n':
			b.WriteString(`\n`)
		case '\r':
			b.WriteString(`\r`)
		case '\t':
			b.WriteString(`\t`)
		case '\b':
			b.WriteString(`\b`)
		case '\f':
			b.WriteString(`\f`)
		default:
			switch {
			case r < 0x20:
				fmt.Fprintf(b, `\u%04x`, r)
			case ensureASCII && r > 0x7e:
				if r > 0xffff {
					r -= 0x10000
					fmt.Fprintf(b, `\u%04x\u%04x`, 0xd800+(r>>10), 0xdc00+(r&0x3ff))
				} else {
					fmt.Fprintf(b, `\u%04x`, r)
				}
			default:
				b.WriteRune(r)
			}
		}
	}
	b.WriteByte('"')
}

// pyWhitespace is the set of characters Python's str.isspace() and \s accept.
const pyWhitespace = "\t\n\v\f\r\x1c\x1d\x1e\x1f \u0085\u00a0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000"

// pyStrip is Python's str.strip().
func pyStrip(s string) string { return strings.Trim(s, pyWhitespace) }

// pyLen counts characters as Python's len() does.
func pyLen(s string) int { return utf8.RuneCountInString(s) }

// pySlice is s[start:end] in characters; end < 0 means to the end.
func pySlice(s string, start, end int) string {
	r := []rune(s)
	if end < 0 || end > len(r) {
		end = len(r)
	}
	if start > end {
		return ""
	}
	return string(r[start:end])
}
