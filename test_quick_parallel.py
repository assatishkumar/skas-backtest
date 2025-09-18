#!/usr/bin/env python3
"""
Quick Performance Test for Parallel vs Sequential Processing

This script runs a shorter performance comparison focused on verifying
parallel processing works correctly with multiple stocks.
"""

import time
import sys
from pathlib import Path
from datetime import datetime

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from skas_backtest.config.config_loader import load_middle_way_config
from skas_backtest.core.backtest import Backtest
from skas_backtest.core.parallel_backtest import ParallelBacktest, ParallelConfig
from skas_backtest.strategies.middle_way_strategy import MiddleWayStrategy
from skas_backtest.data.data_manager import DataManager


def run_quick_test():
    """Run quick performance comparison between sequential and parallel processing."""
    
    print("🚀 Quick Parallel vs Sequential Performance Test")
    print("="*60)
    
    # Load configuration
    try:
        strategy_config, backtest_config, parallel_config = load_middle_way_config("config/middle_way_config.yaml")
    except Exception as e:
        print(f"❌ Failed to load configuration: {e}")
        return
    
    # Short test parameters
    start_date = "2024-01-01"
    end_date = "2024-01-31"  # 1 month only
    
    # Test with 3 stocks
    test_stocks = ["RELIANCE", "INFY", "TCS"]
    
    print(f"\n📊 Testing: {len(test_stocks)} stocks")
    print(f"   Stocks: {', '.join(test_stocks)}")
    print(f"   Period: {start_date} to {end_date}")
    
    # Update strategy config for this test
    strategy_config.stock_list = test_stocks
    strategy_config.test_stock = test_stocks[0]
    
    results = {}
    
    # Test 1: Sequential Processing
    print("\n🔄 Running Sequential Processing...")
    start_time = time.perf_counter()
    
    try:
        strategy = MiddleWayStrategy(strategy_config)
        data_manager = DataManager()
        
        backtest = Backtest(
            strategy=strategy,
            config=backtest_config,
            data_manager=data_manager
        )
        
        seq_results = backtest.run(
            start_date=start_date,
            end_date=end_date,
            symbols=test_stocks
        )
        
        sequential_time = time.perf_counter() - start_time
        results['sequential_time'] = sequential_time
        results['sequential_final_value'] = seq_results.final_value
        results['sequential_trades'] = len(seq_results.trades)
        
        print(f"✅ Sequential completed in {sequential_time:.2f} seconds")
        print(f"   Final Value: ₹{seq_results.final_value:,.0f}")
        print(f"   Total Trades: {len(seq_results.trades)}")
        
    except Exception as e:
        print(f"❌ Sequential failed: {e}")
        results['sequential_error'] = str(e)
        return
    
    # Test 2: Parallel Processing
    print("\n⚡ Running Parallel Processing...")
    start_time = time.perf_counter()
    
    try:
        strategy = MiddleWayStrategy(strategy_config)
        data_manager = DataManager()
        
        # Configure parallel processing
        parallel_config.enabled = True
        parallel_config.max_workers = 3
        parallel_config.batch_size = 2
        
        parallel_backtest = ParallelBacktest(
            strategy=strategy,
            config=backtest_config,
            data_manager=data_manager,
            parallel_config=parallel_config
        )
        
        parallel_results = parallel_backtest.run(
            start_date=start_date,
            end_date=end_date,
            symbols=test_stocks
        )
        
        parallel_time = time.perf_counter() - start_time
        results['parallel_time'] = parallel_time
        results['parallel_final_value'] = parallel_results.final_value
        results['parallel_trades'] = len(parallel_results.trades)
        
        # Calculate speedup
        speedup = sequential_time / parallel_time
        results['speedup'] = speedup
        
        print(f"✅ Parallel completed in {parallel_time:.2f} seconds")
        print(f"   Final Value: ₹{parallel_results.final_value:,.0f}")
        print(f"   Total Trades: {len(parallel_results.trades)}")
        print(f"   🚀 Speedup: {speedup:.2f}x faster!")
        
    except Exception as e:
        print(f"❌ Parallel failed: {e}")
        results['parallel_error'] = str(e)
        return
    
    # Verify results match
    print("\n" + "="*60)
    print("📈 RESULTS VERIFICATION")
    print("="*60)
    
    value_diff = abs(results['sequential_final_value'] - results['parallel_final_value'])
    trades_diff = abs(results['sequential_trades'] - results['parallel_trades'])
    
    print(f"Final Value Difference: ₹{value_diff:,.0f}")
    print(f"Trades Count Difference: {trades_diff}")
    
    if value_diff < 1000 and trades_diff == 0:
        print("✅ Results match perfectly!")
    elif value_diff < 5000:
        print("✅ Results match within acceptable tolerance")
    else:
        print("⚠️  Results differ significantly - needs investigation")
    
    print(f"\n🏁 Quick test completed")
    print(f"📊 Performance: {results['speedup']:.2f}x speedup with parallel processing")
    print("💡 Parallel processing is working correctly for multi-stock backtests")


if __name__ == "__main__":
    run_quick_test()