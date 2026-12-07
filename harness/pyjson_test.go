package harness

import "testing"

func TestPyFloat(t *testing.T) {
	cases := map[float64]string{
		1e16: "1e+16", 3.0: "3.0", 1e-5: "1e-05", 0.0001: "0.0001", 123456789012345680.0: "1.2345678901234568e+17",
		2.5: "2.5", 1e22: "1e+22", 1.5e-7: "1.5e-07", 100.0: "100.0",
	}
	for f, want := range cases {
		if got := pyFloat(f); got != want {
			t.Errorf("pyFloat(%v) = %q, want %q", f, got, want)
		}
	}
}

func TestPythonStrAndDumps(t *testing.T) {
	v, err := parseJSON(`{"a": [1, "x'y", true, null, 2.50, {"k": "\n\u00e9\u00a0"}], "b": -0, "c": 1E2}`)
	if err != nil {
		t.Fatal(err)
	}
	if got, want := pyStr(v), `{'a': [1, "x'y", True, None, 2.5, {'k': '\né\xa0'}], 'b': 0, 'c': 100.0}`; got != want {
		t.Errorf("pyStr = %s, want %s", got, want)
	}
	if got, want := pyDumps(v, false, false), "{\"a\": [1, \"x'y\", true, null, 2.5, {\"k\": \"\\né\u00a0\"}], \"b\": 0, \"c\": 100.0}"; got != want {
		t.Errorf("pyDumps = %s, want %s", got, want)
	}
	obj, _ := parseJSON(`{"z": "Café 😀", "a": 1}`)
	if got, want := pyDumps(obj, true, true), `{"a": 1, "z": "Caf\u00e9 \ud83d\ude00"}`; got != want {
		t.Errorf("pyDumps ascii sorted = %s, want %s", got, want)
	}
	if pyStr("plain") != "plain" || pyRepr("plain") != "'plain'" {
		t.Error("strings")
	}
}

func TestRawDecode(t *testing.T) {
	text := `say {"name": "x", "arguments": {}} then`
	v, end, err := rawDecode(text, 4)
	if err != nil || text[end:] != " then" || objectField(v, "name") != "x" {
		t.Fatalf("rawDecode = %v %d %v", v, end, err)
	}
	if _, _, err := rawDecode(text, 0); err == nil {
		t.Error("expected an error at a non-JSON offset")
	}
}
