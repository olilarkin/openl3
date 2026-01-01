#!/usr/bin/env python
"""
Validate exported OpenL3 models (ONNX and CoreML) against the original TensorFlow model.

This script compares the outputs of exported models with the original TensorFlow/Keras
model to ensure the conversion was successful. It supports both synthetic test data
and real audio files.

Usage:
    # Validate with synthetic data
    python validate_exports.py --onnx-path ./exported_models/openl3_audio_mel256_music_6144.onnx

    # Validate with real audio file
    python validate_exports.py --audio-file test.wav --onnx-path model.onnx --coreml-path model.mlpackage

Requirements:
    pip install onnxruntime coremltools librosa soundfile
"""

import os
import sys
import argparse
import warnings
from typing import Optional, Tuple, Dict, Any

import numpy as np

# Add parent directory to path for openl3 import
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load_and_preprocess_audio(
    audio_path: str,
    input_repr: str = "mel256",
    sr: int = 48000,
) -> np.ndarray:
    """
    Load an audio file and preprocess it to spectrograms.

    Parameters
    ----------
    audio_path : str
        Path to the audio file
    input_repr : str
        Spectrogram representation: "linear", "mel128", or "mel256"
    sr : int
        Sample rate (48000 for OpenL3)

    Returns
    -------
    np.ndarray
        Preprocessed spectrograms with shape (batch, freq, time, 1)
    """
    from openl3.core import preprocess_audio
    import soundfile as sf
    import resampy

    # Load audio
    audio, file_sr = sf.read(audio_path)

    # Convert to mono if stereo
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    # Resample if necessary
    if file_sr != sr:
        audio = resampy.resample(audio, file_sr, sr, filter='kaiser_best')

    # Preprocess to spectrograms
    spectrograms = preprocess_audio(
        audio, sr, hop_size=0.1, input_repr=input_repr, center=True
    )

    return spectrograms.astype(np.float32)


def get_tensorflow_embeddings(
    spectrograms: np.ndarray,
    input_repr: str = "mel256",
    content_type: str = "music",
    embedding_size: int = 6144,
) -> np.ndarray:
    """Get embeddings from the original TensorFlow model."""
    import tensorflow as tf
    from openl3.models import load_audio_embedding_model

    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    tf.get_logger().setLevel("ERROR")

    model = load_audio_embedding_model(
        input_repr=input_repr,
        content_type=content_type,
        embedding_size=embedding_size,
        frontend="librosa"
    )

    embeddings = model.predict(spectrograms, verbose=0)
    return embeddings


def get_onnx_embeddings(
    spectrograms: np.ndarray,
    onnx_path: str,
) -> np.ndarray:
    """Get embeddings from the ONNX model."""
    try:
        import onnxruntime as ort
    except ImportError:
        raise ImportError("onnxruntime not found. Install with: pip install onnxruntime")

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name

    embeddings = sess.run(None, {input_name: spectrograms})[0]
    return embeddings


def get_coreml_embeddings(
    spectrograms: np.ndarray,
    mlmodel_path: str,
    input_name: str = "keras_tensor",
) -> np.ndarray:
    """Get embeddings from the CoreML model."""
    import platform

    try:
        import coremltools as ct
    except ImportError:
        raise ImportError("coremltools not found. Install with: pip install coremltools")

    # Check if we're on macOS - CoreML prediction only works on macOS
    if platform.system() != "Darwin":
        raise RuntimeError(
            "CoreML prediction is only supported on macOS. "
            "Please run validation on a macOS system."
        )

    mlmodel = ct.models.MLModel(mlmodel_path)

    # CoreML processes one sample at a time
    embeddings = []
    for i in range(spectrograms.shape[0]):
        sample = spectrograms[i:i+1]
        output = mlmodel.predict({input_name: sample})
        output_key = list(output.keys())[0]
        emb = output[output_key]
        if hasattr(emb, 'flatten'):
            emb = emb.flatten()
        embeddings.append(emb)

    return np.array(embeddings)


def compare_embeddings(
    ref_embeddings: np.ndarray,
    test_embeddings: np.ndarray,
    name: str = "Test",
    rtol: float = 1e-3,
    atol: float = 1e-4,
) -> Dict[str, Any]:
    """
    Compare two sets of embeddings and return statistics.

    Parameters
    ----------
    ref_embeddings : np.ndarray
        Reference embeddings
    test_embeddings : np.ndarray
        Test embeddings to compare
    name : str
        Name for reporting
    rtol : float
        Relative tolerance for allclose check
    atol : float
        Absolute tolerance for allclose check

    Returns
    -------
    dict
        Comparison statistics
    """
    # Flatten for comparison
    ref_flat = ref_embeddings.flatten()
    test_flat = test_embeddings.flatten()

    # Compute statistics
    abs_diff = np.abs(ref_flat - test_flat)
    rel_diff = abs_diff / (np.abs(ref_flat) + 1e-10)

    stats = {
        "name": name,
        "ref_shape": ref_embeddings.shape,
        "test_shape": test_embeddings.shape,
        "max_abs_diff": float(np.max(abs_diff)),
        "mean_abs_diff": float(np.mean(abs_diff)),
        "median_abs_diff": float(np.median(abs_diff)),
        "max_rel_diff": float(np.max(rel_diff)),
        "mean_rel_diff": float(np.mean(rel_diff)),
        "correlation": float(np.corrcoef(ref_flat, test_flat)[0, 1]),
        "allclose": bool(np.allclose(ref_flat, test_flat, rtol=rtol, atol=atol)),
    }

    # Determine pass/fail
    stats["passed"] = stats["max_abs_diff"] < 1e-2 or stats["allclose"]

    return stats


def print_comparison_results(stats: Dict[str, Any], verbose: bool = True) -> None:
    """Print comparison results."""
    status = "PASSED" if stats["passed"] else "FAILED"
    color_start = "\033[92m" if stats["passed"] else "\033[91m"
    color_end = "\033[0m"

    print(f"\n{stats['name']} Comparison: {color_start}{status}{color_end}")
    print("-" * 50)

    if verbose:
        print(f"  Reference shape:      {stats['ref_shape']}")
        print(f"  Test shape:           {stats['test_shape']}")
        print(f"  Max absolute diff:    {stats['max_abs_diff']:.2e}")
        print(f"  Mean absolute diff:   {stats['mean_abs_diff']:.2e}")
        print(f"  Median absolute diff: {stats['median_abs_diff']:.2e}")
        print(f"  Max relative diff:    {stats['max_rel_diff']:.2e}")
        print(f"  Mean relative diff:   {stats['mean_rel_diff']:.2e}")
        print(f"  Correlation:          {stats['correlation']:.6f}")
        print(f"  np.allclose:          {stats['allclose']}")


def validate_models(
    input_repr: str = "mel256",
    content_type: str = "music",
    embedding_size: int = 6144,
    onnx_path: Optional[str] = None,
    coreml_path: Optional[str] = None,
    audio_path: Optional[str] = None,
    batch_size: int = 4,
    verbose: bool = True,
) -> Tuple[bool, Dict[str, Dict]]:
    """
    Validate exported models against TensorFlow original.

    Parameters
    ----------
    input_repr : str
        Spectrogram representation
    content_type : str
        Content type
    embedding_size : int
        Embedding dimensionality
    onnx_path : str, optional
        Path to ONNX model
    coreml_path : str, optional
        Path to CoreML model
    audio_path : str, optional
        Path to audio file for testing (uses synthetic data if not provided)
    batch_size : int
        Batch size for synthetic data
    verbose : bool
        Print verbose output

    Returns
    -------
    tuple
        (all_passed: bool, results: dict)
    """
    import tensorflow as tf
    from openl3.models import load_audio_embedding_model

    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    tf.get_logger().setLevel("ERROR")

    results = {}
    all_passed = True

    # Get input shape based on representation
    input_shapes = {
        "linear": (257, 197, 1),
        "mel128": (128, 199, 1),
        "mel256": (256, 199, 1),
    }
    input_shape = input_shapes[input_repr]

    # Generate or load test data
    if audio_path:
        if verbose:
            print(f"Loading audio from: {audio_path}")
        spectrograms = load_and_preprocess_audio(audio_path, input_repr)
        if verbose:
            print(f"Generated {spectrograms.shape[0]} spectrogram frames")
    else:
        if verbose:
            print(f"Using synthetic test data (batch_size={batch_size})")
        np.random.seed(42)
        spectrograms = np.random.randn(batch_size, *input_shape).astype(np.float32)

    # Get TensorFlow embeddings (reference)
    if verbose:
        print("\nComputing TensorFlow embeddings...")
    tf_embeddings = get_tensorflow_embeddings(
        spectrograms, input_repr, content_type, embedding_size
    )
    if verbose:
        print(f"TensorFlow embedding shape: {tf_embeddings.shape}")

    # Validate ONNX model
    if onnx_path:
        if verbose:
            print(f"\nValidating ONNX model: {onnx_path}")
        try:
            onnx_embeddings = get_onnx_embeddings(spectrograms, onnx_path)
            stats = compare_embeddings(tf_embeddings, onnx_embeddings, "ONNX vs TensorFlow")
            results["onnx"] = stats
            print_comparison_results(stats, verbose)
            if not stats["passed"]:
                all_passed = False
        except Exception as e:
            print(f"ONNX validation failed: {e}")
            results["onnx"] = {"passed": False, "error": str(e)}
            all_passed = False

    # Validate CoreML model
    if coreml_path:
        if verbose:
            print(f"\nValidating CoreML model: {coreml_path}")
        try:
            coreml_embeddings = get_coreml_embeddings(spectrograms, coreml_path)
            stats = compare_embeddings(tf_embeddings, coreml_embeddings, "CoreML vs TensorFlow")
            results["coreml"] = stats
            print_comparison_results(stats, verbose)
            if not stats["passed"]:
                all_passed = False
        except Exception as e:
            print(f"CoreML validation failed: {e}")
            results["coreml"] = {"passed": False, "error": str(e)}
            all_passed = False

    # Compare ONNX and CoreML if both available
    if onnx_path and coreml_path and "error" not in results.get("onnx", {}) and "error" not in results.get("coreml", {}):
        if verbose:
            print("\nComparing ONNX vs CoreML...")
        try:
            onnx_embeddings = get_onnx_embeddings(spectrograms, onnx_path)
            coreml_embeddings = get_coreml_embeddings(spectrograms, coreml_path)
            stats = compare_embeddings(onnx_embeddings, coreml_embeddings, "ONNX vs CoreML")
            results["onnx_vs_coreml"] = stats
            print_comparison_results(stats, verbose)
        except Exception as e:
            print(f"ONNX vs CoreML comparison failed: {e}")

    return all_passed, results


def main():
    parser = argparse.ArgumentParser(
        description="Validate exported OpenL3 models against TensorFlow original"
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
        "--onnx-path",
        type=str,
        help="Path to ONNX model to validate",
    )
    parser.add_argument(
        "--coreml-path",
        type=str,
        help="Path to CoreML model to validate",
    )
    parser.add_argument(
        "--audio-file",
        type=str,
        help="Path to audio file for testing (uses synthetic data if not provided)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Batch size for synthetic test data (default: 4)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress verbose output",
    )

    args = parser.parse_args()

    if not args.onnx_path and not args.coreml_path:
        parser.error("At least one of --onnx-path or --coreml-path must be specified")

    verbose = not args.quiet

    print("=" * 60)
    print("OpenL3 Model Export Validation")
    print("=" * 60)
    print(f"Configuration:")
    print(f"  Input representation: {args.input_repr}")
    print(f"  Content type: {args.content_type}")
    print(f"  Embedding size: {args.embedding_size}")
    if args.audio_file:
        print(f"  Audio file: {args.audio_file}")
    else:
        print(f"  Test data: Synthetic (batch_size={args.batch_size})")

    all_passed, results = validate_models(
        input_repr=args.input_repr,
        content_type=args.content_type,
        embedding_size=args.embedding_size,
        onnx_path=args.onnx_path,
        coreml_path=args.coreml_path,
        audio_path=args.audio_file,
        batch_size=args.batch_size,
        verbose=verbose,
    )

    print("\n" + "=" * 60)
    if all_passed:
        print("\033[92mAll validations PASSED!\033[0m")
        sys.exit(0)
    else:
        print("\033[91mSome validations FAILED!\033[0m")
        sys.exit(1)


if __name__ == "__main__":
    main()
