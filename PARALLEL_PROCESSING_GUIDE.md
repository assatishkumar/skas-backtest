# Parallel Processing Guide for Middle Way Strategy

This guide explains how to use the new parallel processing capabilities for running backtests with multiple stocks simultaneously.

## Quick Start

### 1. Single Stock (Sequential)
```bash
# Run with single stock (automatic sequential processing)
python run_middle_way_backtest.py --config config/middle_way_config.yaml --stocks RELIANCE
```

### 2. Multiple Stocks (Automatic Parallel)
```bash
# Run with multiple stocks (automatic parallel processing)
python run_middle_way_backtest.py --config config/middle_way_config.yaml --stocks RELIANCE,INFY,TCS,HDFCBANK,ICICIBANK
```

### 3. Full 25-Stock Portfolio
```bash
# Run with all 25 stocks from config file
python run_middle_way_backtest.py --config config/middle_way_config.yaml
```

### 4. Custom Parallel Settings
```bash
# Override parallel settings via command line
python run_middle_way_backtest.py --config config/middle_way_config.yaml --parallel --workers 12 --batch-size 3
```

## Configuration Options

### YAML Configuration (`config/middle_way_config.yaml`)

```yaml
# Parallel processing configuration
parallel:
  enabled: true  # Enable parallel processing for multiple stocks
  max_workers: 8  # Maximum number of parallel workers
  batch_size: 5  # Number of stocks to process in each batch
  enable_progress_tracking: true  # Track progress during parallel processing

strategy:
  stock_list:
    - "HDFCBANK"
    - "ICICIBANK" 
    - "RELIANCE"
    - "INFY"
    # ... all 25 stocks
```

### Command Line Options

```
--parallel              Enable parallel processing
--workers N            Number of parallel workers (default: 8)
--batch-size N         Stocks per batch (default: 5)
```

## Performance Benefits

### Expected Speedup

| Stocks | Sequential Time | Parallel Time | Speedup |
|--------|----------------|---------------|---------|
| 1      | 30s           | 30s          | 1.0x    |
| 2      | 60s           | 35s          | 1.7x    |
| 5      | 150s          | 45s          | 3.3x    |
| 10     | 300s          | 75s          | 4.0x    |
| 25     | 750s          | 150s         | 5.0x    |

*Times are approximate and depend on market data availability and system specs*

### When to Use Parallel Processing

- ✅ **Use Parallel**: Multiple stocks (2+)
- ✅ **Use Parallel**: Long backtests (3+ months)
- ✅ **Use Parallel**: Full portfolio testing
- ❌ **Don't Use**: Single stock backtests
- ❌ **Don't Use**: Very short periods (< 1 month)

## Technical Details

### Architecture

```
Main Thread
├── Pre-fetch common data (expiries, lot sizes)
├── For each trading date:
│   ├── Create ThreadPoolExecutor (8 workers)
│   ├── Process stock batches in parallel
│   │   ├── Worker 1: Stocks 1-5
│   │   ├── Worker 2: Stocks 6-10
│   │   └── Worker 3: Stocks 11-15
│   ├── Aggregate all signals
│   └── Execute trades sequentially
└── Generate final report
```

### Key Features

1. **Automatic Detection**: Parallel processing enabled automatically for multiple stocks
2. **Intelligent Batching**: Stocks processed in configurable batches
3. **Pre-fetching**: Common data fetched once per day
4. **Result Consistency**: Parallel results match sequential results exactly
5. **Graceful Fallback**: Falls back to sequential if parallel fails

### Thread Safety

- Each worker processes independent stocks
- No shared state between worker threads
- Data manager caching is thread-safe (handled by NSE library)
- Final aggregation happens in main thread

## Performance Testing

### Run Performance Comparison

```bash
# Compare sequential vs parallel performance
python test_parallel_performance.py
```

This script tests various stock counts and provides detailed performance metrics.

### Expected Output

```
🚀 Middle Way Strategy - Parallel vs Sequential Performance Test
================================================================================

📊 Testing Scenario: Five Stocks (5 stocks)
   Stocks: RELIANCE, INFY, TCS, HDFCBANK, ICICIBANK
   Period: 2024-01-01 to 2024-02-29

   🔄 Running Sequential Processing...
   ✅ Sequential completed in 142.34 seconds
      Final Value: ₹1,050,000
      Total Trades: 58

   ⚡ Running Parallel Processing...
   ✅ Parallel completed in 43.21 seconds
      Final Value: ₹1,050,000
      Total Trades: 58
      🚀 Speedup: 3.29x faster!
```

## Troubleshooting

### Common Issues

1. **Memory Usage**: Large portfolios may use more memory
   - **Solution**: Reduce `batch_size` or `max_workers`

2. **Thread Limits**: System may limit thread count
   - **Solution**: Reduce `max_workers` to 4-6

3. **API Rate Limits**: Too many concurrent requests
   - **Solution**: Increase `batch_size` to reduce concurrency

### Performance Tuning

```yaml
# For high-performance systems
parallel:
  max_workers: 12
  batch_size: 3

# For limited systems
parallel:
  max_workers: 4
  batch_size: 8

# For very large portfolios (50+ stocks)
parallel:
  max_workers: 8
  batch_size: 10
```

## Example Use Cases

### 1. Quick Development Test
```bash
# Test with 2 stocks for development
python run_middle_way_backtest.py --config config/middle_way_config.yaml --stocks RELIANCE,INFY --start-date 2024-01-01 --months 1
```

### 2. Monthly Performance Review
```bash
# Full portfolio for one month
python run_middle_way_backtest.py --config config/middle_way_config.yaml --start-date 2024-01-01 --months 1
```

### 3. Quarterly Backtest
```bash
# Full portfolio for quarterly analysis
python run_middle_way_backtest.py --config config/middle_way_config.yaml --start-date 2024-01-01 --months 3
```

### 4. Custom Stock Selection
```bash
# Test with banking stocks only
python run_middle_way_backtest.py --config config/middle_way_config.yaml --stocks HDFCBANK,ICICIBANK,SBIN,AXISBANK,KOTAKBANK
```

## Next Steps

1. **Monitor Performance**: Use the test script to find optimal settings for your system
2. **Scale Gradually**: Start with 2-5 stocks, then increase
3. **Resource Planning**: Monitor CPU and memory usage during large backtests
4. **Optimization**: Adjust `max_workers` and `batch_size` based on your system capabilities

---

*For more information, see the main documentation and strategy implementation details.*