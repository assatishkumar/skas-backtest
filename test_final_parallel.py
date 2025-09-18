#!/usr/bin/env python3
"""
Final Test - Verify Parallel Processing Fix

This script tests the P&L consistency fix with different stock counts
to ensure parallel and sequential processing produce identical results.
"""

import time
import sys
from pathlib import Path
from datetime import datetime

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from skas_backtest.config.config_loader import load_middle_way_config
from skas_backtest.core.backtest import Backtest
from skas_backtest.core.parallel_backtest import ParallelBacktest
from skas_backtest.strategies.middle_way_strategy import MiddleWayStrategy
from skas_backtest.data.data_manager import DataManager


def test_scenario(stocks, name, start_date="2024-01-01", end_date="2024-01-31"):
    """Test a specific scenario."""
    print(f"\n📊 Testing: {name}")
    print(f"   Stocks: {', '.join(stocks)}")
    print(f"   Period: {start_date} to {end_date}")
    
    # Load configuration
    strategy_config, backtest_config, parallel_config = load_middle_way_config("config/middle_way_config.yaml")
    
    # Update config for this scenario
    strategy_config.stock_list = stocks
    strategy_config.test_stock = stocks[0]
    
    results = {}
    
    # Test Sequential
    print("   🔄 Sequential...", end=" ")
    start_time = time.perf_counter()
    
    strategy = MiddleWayStrategy(strategy_config)
    data_manager = DataManager()
    backtest = Backtest(strategy=strategy, config=backtest_config, data_manager=data_manager)
    
    seq_results = backtest.run(start_date=start_date, end_date=end_date, symbols=stocks)
    
    sequential_time = time.perf_counter() - start_time
    results['sequential_time'] = sequential_time
    results['sequential_final_value'] = seq_results.final_value
    results['sequential_trades'] = len(seq_results.trades)
    
    print(f"₹{seq_results.final_value:,.0f} ({len(seq_results.trades)} trades, {sequential_time:.1f}s)")
    
    # Test Parallel (if multiple stocks)
    if len(stocks) > 1:
        print("   ⚡ Parallel...", end=" ")
        start_time = time.perf_counter()
        
        strategy = MiddleWayStrategy(strategy_config)
        data_manager = DataManager()
        parallel_config.enabled = True
        parallel_config.max_workers = min(4, len(stocks))
        
        parallel_backtest = ParallelBacktest(
            strategy=strategy, config=backtest_config, 
            data_manager=data_manager, parallel_config=parallel_config
        )
        
        parallel_results = parallel_backtest.run(start_date=start_date, end_date=end_date, symbols=stocks)
        
        parallel_time = time.perf_counter() - start_time
        results['parallel_time'] = parallel_time
        results['parallel_final_value'] = parallel_results.final_value
        results['parallel_trades'] = len(parallel_results.trades)
        
        speedup = sequential_time / parallel_time
        value_diff = abs(results['sequential_final_value'] - results['parallel_final_value'])
        trades_diff = abs(results['sequential_trades'] - results['parallel_trades'])
        
        print(f"₹{parallel_results.final_value:,.0f} ({len(parallel_results.trades)} trades, {parallel_time:.1f}s)")
        print(f"   📈 Speedup: {speedup:.2f}x | Value Diff: ₹{value_diff:,.0f} | Trade Diff: {trades_diff}")
        
        if value_diff == 0 and trades_diff == 0:
            print("   ✅ Perfect match!")
        elif value_diff < 1000:
            print("   ✅ Acceptable match")
        else:
            print("   ❌ Significant difference!")
    else:
        print("   ⏭️  Skipping parallel (single stock)")
    
    return results


def main():
    print("🚀 Final Parallel Processing Verification")
    print("=" * 60)
    
    # Test scenarios
    scenarios = [
        {
            "name": "Two Stocks",
            "stocks": ["RELIANCE", "INFY"]
        },
        {
            "name": "Five Stocks", 
            "stocks": ["RELIANCE", "INFY", "TCS", "HDFCBANK", "ICICIBANK"]
        }
    ]
    
    all_results = []
    
    for scenario in scenarios:
        results = test_scenario(scenario["stocks"], scenario["name"])
        results['name'] = scenario['name']
        results['stock_count'] = len(scenario['stocks'])
        all_results.append(results)
    
    print("\n" + "=" * 60)
    print("📈 FINAL SUMMARY")
    print("=" * 60)
    
    all_perfect = True
    for result in all_results:
        if result.get('parallel_final_value'):
            value_diff = abs(result['sequential_final_value'] - result['parallel_final_value'])
            trades_diff = abs(result['sequential_trades'] - result['parallel_trades'])
            
            print(f"\n{result['name']}:")
            print(f"  Sequential: {result['sequential_time']:.1f}s")
            print(f"  Parallel:   {result['parallel_time']:.1f}s")
            print(f"  Speedup:    {result['sequential_time']/result['parallel_time']:.2f}x")
            
            if value_diff == 0 and trades_diff == 0:
                print(f"  Result:     ✅ Perfect match")
            else:
                print(f"  Result:     ❌ Differs by ₹{value_diff:,.0f} and {trades_diff} trades")
                all_perfect = False
    
    print(f"\n🏁 Test completed: {'All scenarios match perfectly! 🎉' if all_perfect else 'Some scenarios differ ⚠️'}")


if __name__ == "__main__":
    main()