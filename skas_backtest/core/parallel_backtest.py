"""
Parallel backtesting engine for NSE options strategies.

This module provides parallel processing capabilities to run backtests
across multiple stocks simultaneously, significantly improving performance
for large portfolios.
"""

import time
import logging
import threading
from datetime import datetime, date
from typing import Dict, List, Optional, Any, Union
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
import numpy as np
from dataclasses import dataclass

from .backtest import Backtest, BacktestConfig
from .strategy import Strategy, StrategyResult
from .portfolio import Portfolio
from ..data import DataManager
from .risk_manager import RiskManager
from .metrics import MetricsCalculator, BacktestResults


@dataclass
class ParallelConfig:
    """Configuration for parallel processing."""
    enabled: bool = True
    max_workers: int = 4
    batch_size: int = 5
    enable_progress_tracking: bool = True


class ParallelBacktest(Backtest):
    """
    Parallel backtesting engine that processes multiple stocks simultaneously.
    
    This class extends the base Backtest class to provide parallel processing
    capabilities, allowing multiple stocks to be processed concurrently for
    improved performance.
    """
    
    def __init__(
        self,
        strategy: Strategy,
        config: BacktestConfig = None,
        data_manager: DataManager = None,
        parallel_config: ParallelConfig = None
    ):
        """
        Initialize parallel backtest engine.
        
        Args:
            strategy: Trading strategy to execute
            config: Backtest configuration
            data_manager: Data management system
            parallel_config: Parallel processing configuration
        """
        super().__init__(strategy, config, data_manager)
        
        # Initialize logger
        self.logger = logging.getLogger(self.__class__.__name__)
        
        self.parallel_config = parallel_config or ParallelConfig()
        
        # Thread safety lock for strategy state access
        self._strategy_lock = threading.Lock()
        self.logger.info(f"Parallel processing: {'Enabled' if self.parallel_config.enabled else 'Disabled'}")
        if self.parallel_config.enabled:
            self.logger.info(f"Max workers: {self.parallel_config.max_workers}")
            self.logger.info(f"Batch size: {self.parallel_config.batch_size}")
    
    def run(
        self,
        start_date: Union[str, date, datetime],
        end_date: Union[str, date, datetime],
        symbols: Optional[List[str]] = None,
        rebalance_frequency: str = "daily",
        progress_callback: Optional[callable] = None
    ) -> BacktestResults:
        """
        Run parallel backtest across multiple symbols.
        
        Args:
            start_date: Start date for backtest
            end_date: End date for backtest  
            symbols: List of symbols to trade (if None, strategy decides)
            rebalance_frequency: How often to rebalance ("daily", "weekly", "monthly")
            progress_callback: Optional callback for progress updates
            
        Returns:
            BacktestResults object with performance metrics and data
        """
        if not self.parallel_config.enabled or not symbols or len(symbols) <= 1:
            # Fall back to sequential processing
            return super().run(start_date, end_date, symbols, rebalance_frequency, progress_callback)
        
        # Convert dates to datetime.date objects
        start_date = self._parse_date(start_date)
        end_date = self._parse_date(end_date)
        
        self.is_running = True
        
        try:
            # Get trading dates
            trading_dates = self.data_manager.get_trading_dates(start_date, end_date)
            
            # Initialize strategy
            self.strategy.initialize(self.data_manager, self.portfolio, self.config)
            
            # Pre-fetch common data that will be shared across all stocks
            self._pre_fetch_common_data(symbols, trading_dates)
            
            # Main parallel backtesting loop
            for i, current_date in enumerate(trading_dates):
                self.current_date = current_date
                
                # Progress callback
                if progress_callback:
                    progress = (i + 1) / len(trading_dates)
                    progress_callback(progress, current_date)
                
                # Update portfolio with current market data
                self._update_portfolio_values(current_date)
                
                # Generate strategy signals in parallel
                strategy_result = self._generate_signals_parallel(current_date, symbols)
                
                # Process signals through risk management
                if self.config.enable_risk_checks:
                    strategy_result = self.risk_manager.validate_signals(
                        strategy_result, self.portfolio, current_date
                    )
                
                # Execute trades
                self._execute_trades(strategy_result, current_date)
                
                # Record daily portfolio state
                self._record_daily_state(current_date)
                
                # Strategy end-of-day processing
                self.strategy.end_of_day(current_date, self.portfolio)
            
            # Calculate final results
            results = self._calculate_results(start_date, end_date)
            
        finally:
            self.is_running = False
            
        return results
    
    def _pre_fetch_common_data(self, symbols: List[str], trading_dates: List[date]) -> None:
        """
        Pre-fetch common data that can be shared across symbols.
        
        Args:
            symbols: List of symbols to process
            trading_dates: List of trading dates
        """
        start_time = time.perf_counter()
        self.logger.info("Pre-fetching common data...")
        
        # Pre-fetch lot sizes for all symbols (these don't change often)
        self.lot_size_cache = {}
        for symbol in symbols:
            try:
                lot_size = self.data_manager.get_lot_size(symbol, trading_dates[0])
                self.lot_size_cache[symbol] = lot_size
                self.logger.debug(f"Cached lot size for {symbol}: {lot_size}")
            except Exception as e:
                self.logger.warning(f"Failed to cache lot size for {symbol}: {e}")
                self.lot_size_cache[symbol] = 250  # Default fallback
        
        # Pre-fetch monthly expiries
        months = set((d.year, d.month) for d in trading_dates)
        self.expiry_cache = {}
        for year, month in months:
            try:
                expiry = self.data_manager.get_monthly_expiry(year, month)
                self.expiry_cache[(year, month)] = expiry
                self.logger.debug(f"Cached expiry for {year}-{month:02d}: {expiry}")
            except Exception as e:
                self.logger.warning(f"Failed to cache expiry for {year}-{month}: {e}")
        
        elapsed = time.perf_counter() - start_time
        self.logger.info(f"Pre-fetching completed in {elapsed:.2f} seconds")
    
    def _generate_signals_parallel(self, current_date: date, symbols: List[str]) -> StrategyResult:
        """
        Generate strategy signals for multiple symbols in parallel.
        
        This method processes each symbol independently to avoid race conditions,
        then aggregates the results.
        
        Args:
            current_date: Current trading date
            symbols: List of symbols to process
            
        Returns:
            Aggregated StrategyResult from all symbols
        """
        if not self.parallel_config.enabled or len(symbols) <= 1:
            # Fall back to sequential processing
            return self.strategy.generate_signals(current_date, symbols)
        
        all_signals = []
        all_analytics = {}
        
        # Process each symbol individually using ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=self.parallel_config.max_workers) as executor:
            # Submit individual symbol processing tasks
            future_to_symbol = {
                executor.submit(self._process_single_symbol, current_date, symbol): symbol 
                for symbol in symbols
            }
            
            # Collect results as they complete
            for future in as_completed(future_to_symbol):
                symbol = future_to_symbol[future]
                try:
                    symbol_signals, symbol_analytics = future.result()
                    if symbol_signals:
                        all_signals.extend(symbol_signals)
                    if symbol_analytics:
                        all_analytics[symbol] = symbol_analytics
                except Exception as e:
                    self.logger.error(f"Error processing symbol {symbol}: {e}")
                    all_analytics[symbol] = {'error': str(e)}
        
        # Add portfolio-level analytics
        all_analytics['portfolio'] = self.strategy._get_portfolio_analytics(current_date)
        
        return StrategyResult(
            signals=all_signals,
            analytics=all_analytics,
            metadata={'strategy': 'MiddleWay', 'date': current_date, 'parallel': True}
        )
    
    def _process_single_symbol(self, current_date: date, symbol: str) -> tuple:
        """
        Process a single symbol using thread-safe access to main strategy.
        
        This method uses a lock to ensure thread-safe access to the main strategy's
        state, avoiding the complexity of state synchronization.
        
        Args:
            current_date: Current trading date
            symbol: Symbol to process
            
        Returns:
            Tuple of (signals, analytics) for the symbol
        """
        try:
            # Use a lock to ensure thread-safe access to strategy state
            with self._strategy_lock:
                # Generate signals for this symbol using main strategy (thread-safe)
                symbol_signals = self.strategy._generate_symbol_signals(symbol, current_date)
                
                # Get analytics for this symbol
                symbol_analytics = self.strategy._get_symbol_analytics(symbol, current_date)
                
                return symbol_signals, symbol_analytics
                
        except Exception as e:
            self.logger.error(f"Error processing symbol {symbol}: {e}")
            return [], {'error': str(e)}
    
    def get_performance_metrics(self) -> Dict[str, Any]:
        """
        Get parallel processing performance metrics.
        
        Returns:
            Dictionary containing performance metrics
        """
        return {
            'parallel_enabled': self.parallel_config.enabled,
            'max_workers': self.parallel_config.max_workers,
            'batch_size': self.parallel_config.batch_size,
            'symbols_processed': len(self.strategy.get_symbols()),
            'total_positions': len(self.strategy.positions),
            'completed_positions': len(self.strategy.completed_positions)
        }