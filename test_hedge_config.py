#!/usr/bin/env python3
"""
Test script to verify hedge configuration is properly loaded.
"""

from skas_backtest.config.config_loader import load_middle_way_config
from skas_backtest.strategies.middle_way_strategy import MiddleWayStrategy
from datetime import date

# Load configuration
strategy_config, backtest_config, parallel_config = load_middle_way_config("config/middle_way_config.yaml")
print("🔧 Configuration loaded successfully")

# Print hedge-related config
print("\n📊 Hedge Configuration:")
print(f"  hedge_symbol: {getattr(strategy_config, 'hedge_symbol', 'NOT FOUND')}")
print(f"  hedge_otm_pct: {getattr(strategy_config, 'hedge_otm_pct', 'NOT FOUND')}")
print(f"  enable_hedge: {getattr(strategy_config, 'enable_hedge', 'NOT FOUND')}")
print(f"  hedge_rebalance_frequency: {getattr(strategy_config, 'hedge_rebalance_frequency', 'NOT FOUND')}")

# Test strategy initialization
strategy = MiddleWayStrategy(strategy_config)
print(f"\n🚀 Strategy initialized with config: {type(strategy.strategy_config)}")
print(f"  Strategy hedge_symbol: {getattr(strategy.strategy_config, 'hedge_symbol', 'NOT FOUND')}")
print(f"  Strategy enable_hedge: {getattr(strategy.strategy_config, 'enable_hedge', 'NOT FOUND')}")

# Test if hedge should enter on first day of month (without data manager for now)
try:
    # We can't test the full function without data manager, but let's check if the method exists
    print(f"\n🛡️  Hedge Entry Method Available: {hasattr(strategy, '_should_enter_hedge_position')}")
    print(f"  Hedge Signal Generation Method Available: {hasattr(strategy, '_generate_hedge_signals')}")
    print(f"  Hedge Position Attribute: {hasattr(strategy, 'hedge_position')}")
except Exception as e:
    print(f"Error testing hedge methods: {e}")

print("\n✅ Test completed")