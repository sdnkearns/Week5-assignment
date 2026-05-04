package main

import (
	"encoding/csv"
	"fmt"
	"log"
	"os"
	"strconv"
	"time"

	onnxruntime "github.com/yalue/onnxruntime_go"
)

func stringToFloat32Slice(strs []string) ([]float32, error) {
	out := make([]float32, len(strs))
	for i, s := range strs {
		v, err := strconv.ParseFloat(s, 32)
		if err != nil {
			return nil, err
		}
		out[i] = float32(v)
	}
	return out, nil
}

func main() {

	// ---------------- Environment ----------------
	onnxruntime.SetSharedLibraryPath("C:/onnxruntime/lib/onnxruntime.dll")

	err := onnxruntime.InitializeEnvironment()
	if err != nil {
		panic(err)
	}
	defer onnxruntime.DestroyEnvironment()

	// ---------------- Reader ----------------
	f, err := os.Open("test.csv")
	if err != nil {
		panic(err)
	}
	defer f.Close()

	reader := csv.NewReader(f)
	input, err := reader.ReadAll()
	if err != nil {
		panic(err)
	}

	// ---------------- INPUT ----------------
	inputShape := onnxruntime.NewShape(1, 784)
	inputTensor, err := onnxruntime.NewEmptyTensor[float32](inputShape)
	if err != nil {
		log.Fatal(err)
	}
	defer inputTensor.Destroy()

	// ---------------- OUTPUT ----------------
	labelShape := onnxruntime.NewShape(1)
	labelTensor, err := onnxruntime.NewEmptyTensor[int64](labelShape)
	if err != nil {
		log.Fatal(err)
	}
	defer labelTensor.Destroy()
	// probabilities: float32 map output — for sklearn RF, this is a Sequence of Maps,
	// so we use NewEmptyTensor for a flat [1 x num_classes] float32 tensor
	probShape := onnxruntime.NewShape(1, 10)
	probTensor, err := onnxruntime.NewEmptyTensor[float32](probShape)
	if err != nil {
		log.Fatal(err)
	}
	defer probTensor.Destroy()

	// ---------------- SESSION ----------------
	// Use NewAdvancedSession so inputs and outputs can be different types
	session, err := onnxruntime.NewAdvancedSession(
		"mnist_predictor.onnx",
		[]string{"input"},
		[]string{"label", "probabilities"},
		[]onnxruntime.ArbitraryTensor{inputTensor},
		[]onnxruntime.ArbitraryTensor{labelTensor, probTensor},
		nil, // SessionOptions — nil for defaults
	)
	if err != nil {
		log.Fatal(err)
	}
	defer session.Destroy()

	// ---------------- OUTPUT FILE ----------------
	outFile, err := os.Create("onnx_predictions.csv")
	if err != nil {
		log.Fatal("creating output file:", err)
	}
	defer outFile.Close()

	writer := csv.NewWriter(outFile)
	defer writer.Flush()

	if err := writer.Write([]string{"ImageId", "Label"}); err != nil {
		log.Fatal("writing header:", err)
	}

	// ---------------- RUN ----------------
	start := time.Now()

	for i, row := range input[1:] {
		inputData, err := stringToFloat32Slice(row)
		if err != nil {
			log.Fatalf("row %d: %v", i+1, err)
		}

		for j := range inputData {
			inputData[j] /= 255.0
		}

		copy(inputTensor.GetData(), inputData)

		err = session.Run()
		if err != nil {
			log.Fatal(err)
		}

		label := labelTensor.GetData()[0]
		if err := writer.Write([]string{
			strconv.Itoa(i + 1),
			strconv.FormatInt(label, 10),
		}); err != nil {
			log.Fatalf("row %d write error: %v", i+1, err)
		}
	}

	fmt.Printf("Done. %d predictions written to predictions.csv in %v\n", len(input)-1, time.Since(start))

}
