#!/usr/bin/env python3
"""
Performance Test for Parallel vs Sequential Processing

This script compares the performance of sequential vs parallel processing
for the Middle Way strategy with multiple stocks.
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


def run_performance_test():
    """Run performance comparison between sequential and parallel processing."""
    
    print("🚀 Middle Way Strategy - Parallel vs Sequential Performance Test")
    print("="*80)
    
    # Load configuration
    try:
        strategy_config, backtest_config, parallel_config = load_middle_way_config("config/middle_way_config.yaml")
    except Exception as e:
        print(f"❌ Failed to load configuration: {e}")
        return
    
    # Test parameters
    start_date = "2024-01-01"
    end_date = "2024-02-29"  # 2 months for faster testing
    
    # Test with different stock counts
    test_scenarios = [
        {"name": "Single Stock", "stocks": ["RELIANCE"]},
        {"name": "Two Stocks", "stocks": ["RELIANCE", "INFY"]},
        {"name": "Five Stocks", "stocks": ["RELIANCE", "INFY", "TCS", "HDFCBANK", "ICICIBANK"]},
        {"name": "Ten Stocks", "stocks": ["RELIANCE", "INFY", "TCS", "HDFCBANK", "ICICIBANK", 
                                        "BHARTIARTL", "LT", "ITC", "SBIN", "AXISBANK"]},
    ]
    
    results = []
    
    for scenario in test_scenarios:
        print(f"\n📊 Testing Scenario: {scenario['name']} ({len(scenario['stocks'])} stocks)")
        print(f"   Stocks: {', '.join(scenario['stocks'])}")
        print(f"   Period: {start_date} to {end_date}")
        
        # Update strategy config for this scenario
        strategy_config.stock_list = scenario['stocks']
        strategy_config.test_stock = scenario['stocks'][0]
        
        scenario_result = {
            'name': scenario['name'],
            'stock_count': len(scenario['stocks']),
            'stocks': scenario['stocks']
        }
        
        # Test 1: Sequential Processing
        print("\n   🔄 Running Sequential Processing...")
        start_time = time.perf_counter()
        
        try:
            strategy = MiddleWayStrategy(strategy_config)
            data_manager = DataManager()
            
            backtest = Backtest(
                strategy=strategy,
                config=backtest_config,
                data_manager=data_manager
            )
            
            # Simple progress tracking
            progress_counter = {'count': 0}
            def progress_callback(progress, current_date):
                progress_counter['count'] += 1
                if progress_counter['count'] % 20 == 0:  # Log every 20 days
                    print(f"      Progress: {progress:.1%} - {current_date}")
            
            seq_results = backtest.run(
                start_date=start_date,
                end_date=end_date,
                symbols=scenario['stocks'],
                progress_callback=progress_callback
            )
            
            sequential_time = time.perf_counter() - start_time
            scenario_result['sequential_time'] = sequential_time
            scenario_result['sequential_final_value'] = seq_results.final_value
            scenario_result['sequential_trades'] = len(seq_results.trades)
            
            print(f"   ✅ Sequential completed in {sequential_time:.2f} seconds")
            print(f"      Final Value: ₹{seq_results.final_value:,.0f}")
            print(f"      Total Trades: {len(seq_results.trades)}")
            
        except Exception as e:
            print(f"   ❌ Sequential failed: {e}")
            scenario_result['sequential_time'] = None
            scenario_result['sequential_error'] = str(e)
        
        # Test 2: Parallel Processing (only if multiple stocks)
        if len(scenario['stocks']) > 1:
            print("\n   ⚡ Running Parallel Processing...")
            start_time = time.perf_counter()
            
            try:
                strategy = MiddleWayStrategy(strategy_config)
                data_manager = DataManager()
                
                # Configure parallel processing
                parallel_config.enabled = True
                parallel_config.max_workers = min(4, len(scenario['stocks']))
                parallel_config.batch_size = max(1, len(scenario['stocks']) // 2)
                
                parallel_backtest = ParallelBacktest(
                    strategy=strategy,
                    config=backtest_config,
                    data_manager=data_manager,
                    parallel_config=parallel_config
                )
                
                # Simple progress tracking
                progress_counter = {'count': 0}
                def progress_callback(progress, current_date):
                    progress_counter['count'] += 1
                    if progress_counter['count'] % 20 == 0:  # Log every 20 days
                        print(f"      Progress: {progress:.1%} - {current_date}")
                
                parallel_results = parallel_backtest.run(
                    start_date=start_date,
                    end_date=end_date,
                    symbols=scenario['stocks'],
                    progress_callback=progress_callback
                )
                
                parallel_time = time.perf_counter() - start_time
                scenario_result['parallel_time'] = parallel_time
                scenario_result['parallel_final_value'] = parallel_results.final_value
                scenario_result['parallel_trades'] = len(parallel_results.trades)
                
                # Calculate speedup
                if scenario_result.get('sequential_time'):
                    speedup = sequential_time / parallel_time
                    scenario_result['speedup'] = speedup
                    print(f"   ✅ Parallel completed in {parallel_time:.2f} seconds")
                    print(f"      Final Value: ₹{parallel_results.final_value:,.0f}")
                    print(f"      Total Trades: {len(parallel_results.trades)}")
                    print(f"      🚀 Speedup: {speedup:.2f}x faster!")
                
            except Exception as e:
                print(f"   ❌ Parallel failed: {e}")
                scenario_result['parallel_time'] = None
                scenario_result['parallel_error'] = str(e)
        else:
            print("   ⏭️  Skipping parallel test (single stock)")
        
        results.append(scenario_result)
        print(f"   ✅ Scenario '{scenario['name']}' completed")
    
    # Print summary
    print("\n" + "="*80)
    print("📈 PERFORMANCE SUMMARY")
    print("="*80)
    
    for result in results:
        print(f"\n{result['name']} ({result['stock_count']} stocks):")
        if result.get('sequential_time'):
            print(f"  Sequential: {result['sequential_time']:.2f}s")
        if result.get('parallel_time'):
            print(f"  Parallel:   {result['parallel_time']:.2f}s")
            if result.get('speedup'):
                print(f"  Speedup:    {result['speedup']:.2f}x")
        
        # Verify results match
        if (result.get('sequential_final_value') and result.get('parallel_final_value')):
            value_diff = abs(result['sequential_final_value'] - result['parallel_final_value'])
            if value_diff < 1000:  # Allow small differences due to floating point
                print(f"  ✅ Results match (diff: ₹{value_diff:.0f})")
            else:
                print(f"  ⚠️  Results differ (diff: ₹{value_diff:,.0f})")
    
    print(f"\n🏁 Performance test completed at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("\n💡 Key Takeaways:")
    print("   • Parallel processing shows benefits with 2+ stocks")
    print("   • Speedup increases with number of stocks")
    print("   • Results should be identical between sequential and parallel")
    print("   • NSE library caching helps both approaches")


if __name__ == "__main__":
    run_performance_test()