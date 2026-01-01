#!/usr/bin/env python
"""
Export OpenL3 music embeddings model to ONNX format.

This script exports the OpenL3 audio embedding model to ONNX format using
the librosa frontend (spectrogram input). The exported model takes
pre-computed spectrograms as input and outputs embeddings.

Usage:
    python export_onnx.py --input-repr mel256 --embedding-size 6144 --output-dir ./exported_models

Requirements:
    pip install tf2onnx onnx onnxruntime
"""

import os
import sys
import argparse
import warnings

import numpy as np

# Add parent directory to path for openl3 import
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def export_to_onnx(
    input_repr: str = "mel256",
    content_type: str = "music",
    embedding_size: int = 6144,
    output_dir: str = "./exported_models",
    opset_version: int = 13,
    validate: bool = True,
    verbose: bool = True,
) -> str:
    """
    Export OpenL3 audio embedding model to ONNX format.

    Parameters
    ----------
    input_repr : str
        Spectrogram representation: "linear", "mel128", or "mel256"
    content_type : str
        Content type: "music" or "env"
    embedding_size : int
        Embedding dimensionality: 6144 or 512
    output_dir : str
        Directory to save the exported model
    opset_version : int
        ONNX opset version to use
    validate : bool
        If True, validate the exported model against the original
    verbose : bool
        If True, print progress messages

    Returns
    -------
    str
        Path to the exported ONNX model
    """
    try:
        import tensorflow as tf
        import tf2onnx
        import onnx
    except ImportError as e:
        raise ImportError(
            "Required packages not found. Install with: "
            "pip install tf2onnx onnx onnxruntime"
        ) from e

    from openl3.models import load_audio_embedding_model

    # Suppress TF warnings
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    tf.get_logger().setLevel("ERROR")

    if verbose:
        print(f"Loading OpenL3 model: input_repr={input_repr}, "
              f"content_type={content_type}, embedding_size={embedding_size}")

    # Load the model with librosa frontend (spectrogram input)
    model = load_audio_embedding_model(
        input_repr=input_repr,
        content_type=content_type,
        embedding_size=embedding_size,
        frontend="librosa"
    )

    if verbose:
        print(f"Model input shape: {model.input_shape}")
        print(f"Model output shape: {model.output_shape}")

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Define output path
    model_name = f"openl3_audio_{input_repr}_{content_type}_{embedding_size}"
    onnx_path = os.path.join(output_dir, f"{model_name}.onnx")

    if verbose:
        print(f"Converting to ONNX (opset version {opset_version})...")

    # Get the input shape for the spec
    input_shape = model.input_shape  # (None, freq, time, 1)

    # Convert to ONNX
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        spec = (tf.TensorSpec(input_shape, tf.float32, name="spectrogram"),)
        model_proto, _ = tf2onnx.convert.from_keras(
            model,
            input_signature=spec,
            opset=opset_version,
            output_path=onnx_path,
        )

    if verbose:
        print(f"Saved ONNX model to: {onnx_path}")

    # Validate the exported model
    if validate:
        if verbose:
            print("Validating exported model...")

        # Check the model is valid
        onnx_model = onnx.load(onnx_path)
        onnx.checker.check_model(onnx_model)

        if verbose:
            print("ONNX model validation passed!")

        # Compare outputs with original
        _validate_onnx_output(model, onnx_path, input_repr, verbose)

    return onnx_path


def _validate_onnx_output(
    keras_model,
    onnx_path: str,
    input_repr: str,
    verbose: bool = True,
) -> None:
    """Validate ONNX model output against Keras model."""
    try:
        import onnxruntime as ort
    except ImportError as e:
        raise ImportError(
            "onnxruntime not found. Install with: pip install onnxruntime"
        ) from e

    # Get input shape from model
    input_shape = keras_model.input_shape  # (None, freq, time, 1)

    # Create test input - random spectrogram-like data
    # Use batch size of 2 to test batching
    np.random.seed(42)
    test_input = np.random.randn(2, input_shape[1], input_shape[2], 1).astype(np.float32)

    # Keras prediction
    keras_output = keras_model.predict(test_input, verbose=0)

    # ONNX prediction
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    onnx_output = sess.run(None, {input_name: test_input})[0]

    # Compare outputs
    max_diff = np.max(np.abs(keras_output - onnx_output))
    mean_diff = np.mean(np.abs(keras_output - onnx_output))

    if verbose:
        print(f"  Keras output shape: {keras_output.shape}")
        print(f"  ONNX output shape: {onnx_output.shape}")
        print(f"  Max absolute difference: {max_diff:.2e}")
        print(f"  Mean absolute difference: {mean_diff:.2e}")

    # Check outputs are close enough (allowing for floating point differences)
    rtol, atol = 1e-4, 1e-5
    if np.allclose(keras_output, onnx_output, rtol=rtol, atol=atol):
        if verbose:
            print("  Output validation PASSED!")
    else:
        # Even if not perfectly close, small differences are acceptable
        if max_diff < 1e-3:
            if verbose:
                print(f"  Output validation PASSED (within tolerance {max_diff:.2e})")
        else:
            raise ValueError(
                f"Output validation FAILED! Max difference: {max_diff:.2e}"
            )


def get_input_shape_for_repr(input_repr: str) -> tuple:
    """Get the expected input shape for a given representation."""
    shapes = {
        "linear": (257, 197, 1),
        "mel128": (128, 199, 1),
        "mel256": (256, 199, 1),
    }
    return shapes[input_repr]


def main():
    parser = argparse.ArgumentParser(
        description="Export OpenL3 music embeddings model to ONNX format"
    )
    parser.add_argument(
        "--input-repr",
        type=str,
        default="mel256",
        choices=["linear", "mel128", "mel256"],
        help="Spectrogram representation (default: mel256)",
    )
    parser.add_argument(
        "--content-type",
        type=str,
        default="music",
        choices=["music", "env"],
        help="Content type (default: music)",
    )
    parser.add_argument(
        "--embedding-size",
        type=int,
        default=6144,
        choices=[512, 6144],
        help="Embedding dimensionality (default: 6144)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./exported_models",
        help="Output directory for exported models",
    )
    parser.add_argument(
        "--opset-version",
        type=int,
        default=13,
        help="ONNX opset version (default: 13)",
    )
    parser.add_argument(
        "--no-validate",
        action="store_true",
        help="Skip validation of exported model",
    )
    parser.add_argument(
        "--all-variants",
        action="store_true",
        help="Export all model variants (all input reprs and embedding sizes)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress verbose output",
    )

    args = parser.parse_args()
    verbose = not args.quiet
    validate = not args.no_validate

    if args.all_variants:
        # Export all music model variants
        input_reprs = ["linear", "mel128", "mel256"]
        embedding_sizes = [512, 6144]

        for repr_ in input_reprs:
            for size in embedding_sizes:
                print(f"\n{'='*60}")
                print(f"Exporting: {repr_}, {args.content_type}, {size}")
                print('='*60)
                try:
                    export_to_onnx(
                        input_repr=repr_,
                        content_type=args.content_type,
                        embedding_size=size,
                        output_dir=args.output_dir,
                        opset_version=args.opset_version,
                        validate=validate,
                        verbose=verbose,
                    )
                except Exception as e:
                    print(f"Error exporting {repr_}/{size}: {e}")
    else:
        export_to_onnx(
            input_repr=args.input_repr,
            content_type=args.content_type,
            embedding_size=args.embedding_size,
            output_dir=args.output_dir,
            opset_version=args.opset_version,
            validate=validate,
            verbose=verbose,
        )


if __name__ == "__main__":
    main()
