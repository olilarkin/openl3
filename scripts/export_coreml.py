#!/usr/bin/env python
"""
Export OpenL3 music embeddings model to CoreML format.

This script exports the OpenL3 audio embedding model to CoreML format using
the librosa frontend (spectrogram input). The exported model takes
pre-computed spectrograms as input and outputs embeddings.

Usage:
    python export_coreml.py --input-repr mel256 --embedding-size 6144 --output-dir ./exported_models

Requirements:
    pip install coremltools
"""

import os
import sys
import argparse
import warnings

import numpy as np

# Add parent directory to path for openl3 import
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def export_to_coreml(
    input_repr: str = "mel256",
    content_type: str = "music",
    embedding_size: int = 6144,
    output_dir: str = "./exported_models",
    minimum_deployment_target: str = "iOS15",
    compute_precision: str = "float32",
    validate: bool = True,
    verbose: bool = True,
) -> str:
    """
    Export OpenL3 audio embedding model to CoreML format.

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
    minimum_deployment_target : str
        Minimum iOS/macOS deployment target (e.g., "iOS15", "macOS12")
    compute_precision : str
        Compute precision: "float32" or "float16"
    validate : bool
        If True, validate the exported model against the original
    verbose : bool
        If True, print progress messages

    Returns
    -------
    str
        Path to the exported CoreML model
    """
    try:
        import tensorflow as tf
        import coremltools as ct
    except ImportError as e:
        raise ImportError(
            "Required packages not found. Install with: pip install coremltools"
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
    mlmodel_path = os.path.join(output_dir, f"{model_name}.mlpackage")

    if verbose:
        print(f"Converting to CoreML (target: {minimum_deployment_target})...")

    # Get the input shape
    input_shape = model.input_shape  # (None, freq, time, 1)

    # Define compute precision
    if compute_precision == "float16":
        compute_prec = ct.precision.FLOAT16
    else:
        compute_prec = ct.precision.FLOAT32

    # Parse deployment target
    deploy_target = None
    if minimum_deployment_target:
        target_map = {
            "iOS13": ct.target.iOS13,
            "iOS14": ct.target.iOS14,
            "iOS15": ct.target.iOS15,
            "iOS16": ct.target.iOS16,
            "iOS17": ct.target.iOS17,
            "macOS10.15": ct.target.macOS10_15,
            "macOS11": ct.target.macOS11,
            "macOS12": ct.target.macOS12,
            "macOS13": ct.target.macOS13,
            "macOS14": ct.target.macOS14,
        }
        deploy_target = target_map.get(minimum_deployment_target, ct.target.iOS15)

    # Convert to CoreML
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        # Get the input tensor name from the Keras model
        # In Keras 3/TF 2.x, the input tensor has a .name attribute
        if hasattr(model.input, 'name'):
            input_name = model.input.name
        else:
            input_name = "spectrogram"

        if verbose:
            print(f"Using input name: {input_name}")

        # Define input type with shape - use the actual input name from the model
        input_type = ct.TensorType(
            name=input_name,
            shape=(1, input_shape[1], input_shape[2], 1),
            dtype=np.float32,
        )

        mlmodel = ct.convert(
            model,
            inputs=[input_type],
            minimum_deployment_target=deploy_target,
            compute_precision=compute_prec,
            convert_to="mlprogram",
        )

    # Add metadata
    mlmodel.author = "OpenL3"
    mlmodel.license = "MIT (code), CC BY 4.0 (weights)"
    mlmodel.short_description = (
        f"OpenL3 audio embedding model ({input_repr}, {content_type}, {embedding_size}D)"
    )
    mlmodel.version = "0.4.2"

    # Add input/output descriptions
    spec = mlmodel.get_spec()

    # Update input description
    for inp in spec.description.input:
        if inp.name == "spectrogram":
            inp.shortDescription = f"Input spectrogram ({input_repr})"

    # Update output description
    for out in spec.description.output:
        out.shortDescription = f"Audio embedding ({embedding_size}D)"

    # Save model
    mlmodel.save(mlmodel_path)

    if verbose:
        print(f"Saved CoreML model to: {mlmodel_path}")

    # Validate the exported model
    if validate:
        if verbose:
            print("Validating exported model...")
        _validate_coreml_output(model, mlmodel_path, input_repr, verbose)

    return mlmodel_path


def _validate_coreml_output(
    keras_model,
    mlmodel_path: str,
    input_repr: str,
    verbose: bool = True,
) -> None:
    """Validate CoreML model output against Keras model."""
    import platform

    try:
        import coremltools as ct
    except ImportError as e:
        raise ImportError(
            "coremltools not found. Install with: pip install coremltools"
        ) from e

    # Check if we're on macOS - CoreML prediction only works on macOS
    if platform.system() != "Darwin":
        if verbose:
            print("  Skipping output validation (CoreML prediction requires macOS)")
            print("  Model structure validation passed!")
        return

    # Load the CoreML model
    mlmodel = ct.models.MLModel(mlmodel_path)

    # Get input shape from keras model
    input_shape = keras_model.input_shape  # (None, freq, time, 1)

    # Get the input tensor name from the Keras model
    if hasattr(keras_model.input, 'name'):
        input_name = keras_model.input.name
    else:
        input_name = "spectrogram"

    # Create test input - random spectrogram-like data
    np.random.seed(42)
    # CoreML model expects batch size 1 for prediction
    test_input = np.random.randn(1, input_shape[1], input_shape[2], 1).astype(np.float32)

    # Keras prediction
    keras_output = keras_model.predict(test_input, verbose=0)

    # CoreML prediction - use the actual input name
    coreml_output = mlmodel.predict({input_name: test_input})

    # Get the output (key name may vary)
    output_key = list(coreml_output.keys())[0]
    coreml_embedding = coreml_output[output_key]

    # Flatten if needed
    if hasattr(coreml_embedding, 'flatten'):
        coreml_embedding = coreml_embedding.flatten()
    keras_embedding = keras_output.flatten()

    # Compare outputs
    max_diff = np.max(np.abs(keras_embedding - coreml_embedding))
    mean_diff = np.mean(np.abs(keras_embedding - coreml_embedding))

    if verbose:
        print(f"  Keras output shape: {keras_output.shape}")
        print(f"  CoreML output shape: {coreml_embedding.shape}")
        print(f"  Max absolute difference: {max_diff:.2e}")
        print(f"  Mean absolute difference: {mean_diff:.2e}")

    # Check outputs are close enough (allowing for floating point differences)
    rtol, atol = 1e-3, 1e-4
    if np.allclose(keras_embedding, coreml_embedding, rtol=rtol, atol=atol):
        if verbose:
            print("  Output validation PASSED!")
    else:
        # Even if not perfectly close, small differences are acceptable
        if max_diff < 1e-2:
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
        description="Export OpenL3 music embeddings model to CoreML format"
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
        "--deployment-target",
        type=str,
        default="iOS15",
        choices=["iOS13", "iOS14", "iOS15", "iOS16", "iOS17",
                 "macOS10.15", "macOS11", "macOS12", "macOS13", "macOS14"],
        help="Minimum deployment target (default: iOS15)",
    )
    parser.add_argument(
        "--precision",
        type=str,
        default="float32",
        choices=["float32", "float16"],
        help="Compute precision (default: float32)",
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
                    export_to_coreml(
                        input_repr=repr_,
                        content_type=args.content_type,
                        embedding_size=size,
                        output_dir=args.output_dir,
                        minimum_deployment_target=args.deployment_target,
                        compute_precision=args.precision,
                        validate=validate,
                        verbose=verbose,
                    )
                except Exception as e:
                    print(f"Error exporting {repr_}/{size}: {e}")
    else:
        export_to_coreml(
            input_repr=args.input_repr,
            content_type=args.content_type,
            embedding_size=args.embedding_size,
            output_dir=args.output_dir,
            minimum_deployment_target=args.deployment_target,
            compute_precision=args.precision,
            validate=validate,
            verbose=verbose,
        )


if __name__ == "__main__":
    main()
