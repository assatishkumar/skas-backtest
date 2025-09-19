#!/usr/bin/env python3
"""
Test NIFTY hedge implementation with multi-month backtest.
"""

import sys
import os
from datetime import date

# Add project root to path
sys.path.insert(0, os.path.abspath('.'))

from skas_backtest.config.config_loader import load_middle_way_config
from skas_backtest.strategies.middle_way_strategy import MiddleWayStrategy
from skas_backtest.core.backtest import Backtest
from skas_backtest.data import DataManager

def test_hedge_backtest():
    """Test hedge functionality with 3-month backtest"""
    
    print("🛡️  Testing NIFTY Hedge Implementation")
    print("="*50)
    
    # Load configuration
    strategy_config, backtest_config, _ = load_middle_way_config("config/middle_way_config.yaml")
    
    # Modify for 3-month test with single stock
    strategy_config.test_stock = "RELIANCE"
    strategy_config.stock_list = ["RELIANCE"]
    backtest_config.initial_capital = 200000
    
    print(f"📊 Configuration:")
    print(f"  Hedge Enabled: {strategy_config.enable_hedge}")
    print(f"  Hedge Symbol: {strategy_config.hedge_symbol}")
    print(f"  Hedge OTM %: {strategy_config.hedge_otm_pct:.1%}")
    print(f"  Period: 2024-01-01 to 2024-03-31 (3 months)")
    
    # Initialize strategy and backtest
    strategy = MiddleWayStrategy(strategy_config)
    data_manager = DataManager()
    backtest = Backtest(
        strategy=strategy,
        config=backtest_config,
        data_manager=data_manager
    )
    
    print(f"\n🚀 Running backtest...")
    
    # Run 3-month backtest to capture hedge activity
    results = backtest.run(
        start_date=date(2024, 1, 1),
        end_date=date(2024, 3, 31),
        symbols=["RELIANCE"]
    )
    
    print(f"\n🎯 Results Summary:")
    print(f"  Portfolio Value: ₹{results.final_value:,.0f}")
    print(f"  Total P&L: ₹{results.final_value - results.initial_capital:,.0f}")
    print(f"  Total Trades: {len(results.trades)}")
    
    # Check for hedge trades
    hedge_trades = []
    stock_trades = []
    
    for _, trade in results.trades.iterrows():
        reason = str(trade.get('strategy_reason', ''))
        symbol = str(trade.get('symbol', ''))
        
        if 'hedge' in reason.lower() or symbol == 'NIFTY':
            hedge_trades.append(trade)
        else:
            stock_trades.append(trade)
    
    print(f"\n🛡️  Hedge Analysis:")
    print(f"  Total Hedge Trades: {len(hedge_trades)}")
    print(f"  Total Stock Trades: {len(stock_trades)}")
    
    if hedge_trades:
        print(f"\n  Hedge Trade Details:")
        for _, trade in pd.DataFrame(hedge_trades).iterrows():
            action = trade.get('action', '')
            symbol = trade.get('symbol', '')
            strike = trade.get('strike', 0)
            option_type = trade.get('option_type', '')
            price = trade.get('price', 0)
            date_str = trade.get('date', '')
            reason = trade.get('strategy_reason', '')
            
            action_str = action.value if hasattr(action, 'value') else str(action)
            option_str = option_type.value if hasattr(option_type, 'value') else str(option_type)
            
            print(f"    {date_str}: {action_str} {symbol} {option_str}@{strike} @ ₹{price:.2f}")
            print(f"      Reason: {reason}")
    else:
        print(f"  ⚠️  No hedge trades found - checking strategy logic...")
        
        # Check if hedge should have been triggered
        print(f"  Strategy hedge config:")
        print(f"    enable_hedge: {strategy.strategy_config.enable_hedge}")
        print(f"    hedge_symbol: {strategy.strategy_config.hedge_symbol}")
    
    print(f"\n✅ Test completed")
    return results

if __name__ == "__main__":
    import pandas as pd
    results = test_hedge_backtest()