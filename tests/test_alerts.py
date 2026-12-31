from src.alerts import pH_screening_message

def test_low_ph_alert():
    assert "below" in pH_screening_message(5.5).lower()

def test_high_ph_alert():
    assert "above" in pH_screening_message(9.0).lower()

def test_in_range_does_not_claim_safety():
    assert "does not establish" in pH_screening_message(7.2).lower()
