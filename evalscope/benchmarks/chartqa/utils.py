from decimal import MAX_EMAX, MAX_PREC, MIN_EMIN, Decimal, localcontext


def relaxed_correctness(prediction: str, target: str, max_relative_change: float = 0.05) -> bool:
    """Calculates relaxed correctness.

    The correctness tolerates certain error ratio defined by max_relative_change.
    See https://arxiv.org/pdf/2203.10244.pdf, end of section 5.1:
    “Following Methani et al. (2020), we use a relaxed accuracy measure for the
    numeric answers to allow a minor inaccuracy that may result from the automatic
    data extraction process. We consider an answer to be correct if it is within
    5% of the gold answer. For non-numeric answers, we still need an exact match
    to consider an answer to be correct.”

    Adapted from https://github.com/QwenLM/Qwen-VL/blob/34b4c0ee7b07726371b960911f249fe61b362ca3/eval_mm/evaluate_vqa.py#L113
    Args:
      prediction: Predicted answer text.
      target: Reference answer text.
      max_relative_change: Inclusive tolerance relative to the magnitude of the target.

    Returns:
      Whether the prediction was correct given the specified tolerance.
    """  # noqa: E501

    def _to_decimal(text: str) -> Decimal | None:
        number = text.rstrip('%')
        try:
            # Preserve the numeric syntax accepted by ChartQA (e.g. "1__0" is a text label).
            float(number)
        except ValueError:
            return None
        value = Decimal(number)
        return value.scaleb(-2) if text.endswith('%') else value

    # The bounds use only decimal sums and products. Keep them exact regardless of the caller's precision.
    with localcontext(prec=MAX_PREC, Emin=MIN_EMIN, Emax=MAX_EMAX, traps=[]):
        predicted = _to_decimal(prediction)
        reference = _to_decimal(target)
        if predicted is None or reference is None:
            return prediction.lower() == target.lower()
        if not predicted.is_finite() or not reference.is_finite():
            return False
        if reference.is_zero():
            return predicted.is_zero()
        margin = abs(reference) * Decimal(str(max_relative_change))
        return reference - margin <= predicted <= reference + margin
