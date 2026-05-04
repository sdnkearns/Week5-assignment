package main

import (
	"math"
	"testing"
)

func TestStringToFloat32Slice(t *testing.T) {
	tests := []struct {
		name    string
		input   []string
		want    []float32
		wantErr bool
	}{
		{
			name:    "valid integers",
			input:   []string{"0", "128", "255"},
			want:    []float32{0, 128, 255},
			wantErr: false,
		},
		{
			name:    "valid floats",
			input:   []string{"0.5", "1.25", "3.14"},
			want:    []float32{0.5, 1.25, 3.14},
			wantErr: false,
		},
		{
			name:    "mnist pixel range 0-255",
			input:   []string{"0", "127", "255"},
			want:    []float32{0.0, 127.0, 255.0},
			wantErr: false,
		},
		{
			name:    "single element",
			input:   []string{"42"},
			want:    []float32{42},
			wantErr: false,
		},
		{
			name:    "empty slice",
			input:   []string{},
			want:    []float32{},
			wantErr: false,
		},
		{
			name:    "negative values",
			input:   []string{"-1.0", "-255"},
			want:    []float32{-1.0, -255},
			wantErr: false,
		},
		{
			name:    "invalid string — letters",
			input:   []string{"abc"},
			want:    nil,
			wantErr: true,
		},
		{
			name:    "invalid string — mixed",
			input:   []string{"12", "bad", "34"},
			want:    nil,
			wantErr: true,
		},
		{
			name:    "invalid string — empty element",
			input:   []string{""},
			want:    nil,
			wantErr: true,
		},
		{
			name:    "whitespace string",
			input:   []string{" "},
			want:    nil,
			wantErr: true,
		},
		{
			name:  "float32 precision loss from float64",
			input: []string{"1.0000001"},
			// ParseFloat parses as float64 then cast to float32, so precision is lost
			want:    []float32{float32(1.0000001)},
			wantErr: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := stringToFloat32Slice(tt.input)

			if (err != nil) != tt.wantErr {
				t.Fatalf("stringToFloat32Slice() error = %v, wantErr %v", err, tt.wantErr)
			}
			if tt.wantErr {
				return
			}

			if len(got) != len(tt.want) {
				t.Fatalf("len(got) = %d, want %d", len(got), len(tt.want))
			}

			for i := range tt.want {
				if math.Abs(float64(got[i])-float64(tt.want[i])) > 1e-6 {
					t.Errorf("index %d: got %v, want %v", i, got[i], tt.want[i])
				}
			}
		})
	}
}

// TestStringToFloat32SliceNormalization mirrors the normalization done in main:
// dividing each pixel value by 255.0 to scale into [0, 1].
func TestStringToFloat32SliceNormalization(t *testing.T) {
	input := []string{"0", "128", "255"}
	got, err := stringToFloat32Slice(input)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	for i := range got {
		got[i] /= 255.0
	}

	want := []float32{0.0, 128.0 / 255.0, 1.0}
	for i, w := range want {
		if math.Abs(float64(got[i])-float64(w)) > 1e-6 {
			t.Errorf("normalized[%d]: got %v, want %v", i, got[i], w)
		}
	}
}

// TestStringToFloat32SliceLargeInput checks that a 784-element row (one MNIST
// image) is parsed without error and produces the correct length output.
func TestStringToFloat32SliceLargeInput(t *testing.T) {
	// Build a fake 784-pixel row of all "128"
	row := make([]string, 784)
	for i := range row {
		row[i] = "128"
	}

	got, err := stringToFloat32Slice(row)
	if err != nil {
		t.Fatalf("unexpected error on 784-element row: %v", err)
	}
	if len(got) != 784 {
		t.Errorf("expected length 784, got %d", len(got))
	}
	for i, v := range got {
		if v != 128.0 {
			t.Errorf("element %d: got %v, want 128.0", i, v)
		}
	}
}
