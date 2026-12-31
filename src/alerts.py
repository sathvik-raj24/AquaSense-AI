def pH_screening_message(value, lower=6.5, upper=8.5):
    if value < lower:
        return f"Estimated pH is below the illustrative screening band ({lower}–{upper}). Confirm with a calibrated measurement and expert review."
    if value > upper:
        return f"Estimated pH is above the illustrative screening band ({lower}–{upper}). Confirm with a calibrated measurement and expert review."
    return f"Estimated pH is within the illustrative screening band ({lower}–{upper}). This does not establish that the water is safe to drink."
