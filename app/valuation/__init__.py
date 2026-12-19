"""Shared auction valuation. Use service.Evidence.estimate for observations.

Use Bank(room=...) to select venue data. Live bids use the confirmed
room rules. Reports read an existing posterior via
summary.describe and must not estimate their own layouts or item prices.
"""
