"""
Configuration Loader for SKAS Backtest Framework

This module handles loading and validation of YAML configuration files
for the Middle Way strategy and backtest engine.
"""

import yaml
import os
from pathlib import Path
from typing import Dict, Any, List, Optional
import logging

from ..strategies.middle_way_strategy import MiddleWayConfig
from ..core.backtest import BacktestConfig
from ..core.parallel_backtest import ParallelConfig


class ConfigValidationError(Exception):
    """Raised when configuration validation fails"""
    pass


class ConfigLoader:
    """Loads and validates YAML configuration files"""
    
    def __init__(self, config_dir: Optional[str] = None):
        """
        Initialize ConfigLoader
        
        Args:
            config_dir: Directory containing config files. Defaults to project root/config
        """
        if config_dir is None:
            # Default to project root/config
            project_root = Path(__file__).parent.parent.parent
            config_dir = project_root / "config"
        
        self.config_dir = Path(config_dir)
        self.logger = logging.getLogger(__name__)
        
    def load_yaml_config(self, config_file: str) -> Dict[str, Any]:
        """
        Load YAML configuration file
        
        Args:
            config_file: Name of config file (e.g., 'middle_way_config.yaml')
            
        Returns:
            Dict containing configuration data
            
        Raises:
            FileNotFoundError: If config file doesn't exist
            yaml.YAMLError: If YAML parsing fails
        """
        config_path = self.config_dir / config_file
        
        if not config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")
        
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                config_data = yaml.safe_load(f)
            
            self.logger.info(f"Successfully loaded config from: {config_path}")
            return config_data
            
        except yaml.YAMLError as e:
            raise yaml.YAMLError(f"Failed to parse YAML config {config_path}: {e}")
    
    def validate_strategy_config(self, config_data: Dict[str, Any]) -> None:
        """
        Validate strategy configuration parameters
        
        Args:
            config_data: Configuration dictionary
            
        Raises:
            ConfigValidationError: If validation fails
        """
        if 'strategy' not in config_data:
            raise ConfigValidationError("Missing 'strategy' section in config")
        
        strategy_config = config_data['strategy']
        required_fields = [
            'test_stock', 'stock_list', 'total_capital', 'capital_per_stock',
            'portfolio_stop_loss_pct', 'position_profit_target_pct'
        ]
        
        for field in required_fields:
            if field not in strategy_config:
                raise ConfigValidationError(f"Missing required field: strategy.{field}")
        
        # Validate percentage fields
        percentage_fields = [
            'portfolio_stop_loss_pct', 'position_profit_target_pct',
            'leg_profit_target_pct', 'adjustment_trigger_buffer_pct',
            'min_leg_premium_pct', 'margin_percentage', 'adjustment_strike_offset_pct',
            'leg_stop_loss_pct'
        ]
        
        for field in percentage_fields:
            if field in strategy_config:
                value = strategy_config[field]
                if not isinstance(value, (int, float)) or value < 0:
                    raise ConfigValidationError(
                        f"Field '{field}' must be a non-negative number, got: {value}"
                    )
        
        # Validate stock list
        stock_list = strategy_config.get('stock_list', [])
        if not isinstance(stock_list, list) or len(stock_list) == 0:
            raise ConfigValidationError("stock_list must be a non-empty list")
        
        # Validate test_stock is in stock_list
        test_stock = strategy_config.get('test_stock')
        if test_stock not in stock_list:
            raise ConfigValidationError(
                f"test_stock '{test_stock}' must be present in stock_list"
            )
        
        # Validate capital values
        total_capital = strategy_config.get('total_capital', 0)
        capital_per_stock = strategy_config.get('capital_per_stock', 0)
        
        if total_capital <= 0:
            raise ConfigValidationError("total_capital must be positive")
        
        if capital_per_stock <= 0:
            raise ConfigValidationError("capital_per_stock must be positive")
        
        if capital_per_stock > total_capital:
            raise ConfigValidationError("capital_per_stock cannot exceed total_capital")
    
    def validate_backtest_config(self, config_data: Dict[str, Any]) -> None:
        """
        Validate backtest configuration parameters
        
        Args:
            config_data: Configuration dictionary
            
        Raises:
            ConfigValidationError: If validation fails
        """
        if 'backtest' not in config_data:
            self.logger.warning("No 'backtest' section found, using defaults")
            return
        
        backtest_config = config_data['backtest']
        
        # Validate numeric fields
        numeric_fields = [
            'initial_capital', 'commission_per_trade', 'commission_rate',
            'slippage_bps', 'max_positions'
        ]
        
        for field in numeric_fields:
            if field in backtest_config:
                value = backtest_config[field]
                if not isinstance(value, (int, float)) or value < 0:
                    raise ConfigValidationError(
                        f"Field 'backtest.{field}' must be a non-negative number, got: {value}"
                    )
    
    def create_strategy_config(self, config_data: Dict[str, Any]) -> MiddleWayConfig:
        """
        Create MiddleWayConfig object from configuration data
        
        Args:
            config_data: Configuration dictionary
            
        Returns:
            MiddleWayConfig object
            
        Raises:
            ConfigValidationError: If configuration is invalid
        """
        self.validate_strategy_config(config_data)
        
        strategy_data = config_data['strategy']
        
        # Create MiddleWayConfig with all parameters
        config = MiddleWayConfig(
            # Basic configuration
            test_stock=strategy_data['test_stock'],
            stock_list=strategy_data['stock_list'],
            total_capital=strategy_data['total_capital'],
            capital_per_stock=strategy_data['capital_per_stock'],
            
            # Risk parameters
            portfolio_stop_loss_pct=strategy_data['portfolio_stop_loss_pct'],
            position_profit_target_pct=strategy_data['position_profit_target_pct'],
            
            # Hedge parameters
            hedge_symbol=strategy_data.get('hedge_symbol', 'NIFTY'),
            hedge_otm_pct=strategy_data.get('hedge_otm_pct', 0.04),
            
            # Adjustment constraints
            max_adjustments_per_stock=strategy_data.get('max_adjustments_per_stock', 2),
            min_days_between_adjustments=strategy_data.get('min_days_between_adjustments', 1),
            
            # Exit timing
            exit_days_before_expiry=strategy_data.get('exit_days_before_expiry', 1),
            
            # Leg-level profit booking
            enable_leg_profit_booking=strategy_data.get('enable_leg_profit_booking', True),
            leg_profit_target_pct=strategy_data.get('leg_profit_target_pct', 0.80),
            
            # Adjustment trigger buffer
            adjustment_trigger_buffer_pct=strategy_data.get('adjustment_trigger_buffer_pct', 0.01),
            
            # Premium threshold configuration
            min_leg_premium_pct=strategy_data.get('min_leg_premium_pct', 0.05),
            skip_low_premium_legs=strategy_data.get('skip_low_premium_legs', True),
            
            # Position sizing
            lots_per_stock_position=strategy_data.get('lots_per_stock_position', 1),
            lots_per_hedge_position=strategy_data.get('lots_per_hedge_position', 1),
            
            # Margin configuration
            margin_percentage=strategy_data.get('margin_percentage', 0.25),
            
            # NEW: Adjustment strike configuration
            adjustment_strike_offset_pct=strategy_data.get('adjustment_strike_offset_pct', 0.00),
            
            # NEW: Leg-level stop loss configuration
            enable_leg_stop_loss=strategy_data.get('enable_leg_stop_loss', False),
            leg_stop_loss_pct=strategy_data.get('leg_stop_loss_pct', 2.00),
            
            # HEDGE: NIFTY hedge configuration
            enable_hedge=strategy_data.get('enable_hedge', True),
            hedge_rebalance_frequency=strategy_data.get('hedge_rebalance_frequency', 'monthly'),
            hedge_exit_days_before_expiry=strategy_data.get('hedge_exit_days_before_expiry', 1),
            hedge_stop_loss_pct=strategy_data.get('hedge_stop_loss_pct', 0.80),

            # ENTRY STRATEGY: Configurable strike selection methods
            entry_strategy=strategy_data.get('entry_strategy', 'prev_month_range'),

            # Delta-based strategy parameters
            target_call_delta=strategy_data.get('target_call_delta', 0.30),
            target_put_delta=strategy_data.get('target_put_delta', 0.30),

            # Fixed OTM strategy parameters
            call_otm_pct=strategy_data.get('call_otm_pct', 0.05),
            put_otm_pct=strategy_data.get('put_otm_pct', 0.05),

            # ATR-based strategy parameters
            atr_periods=strategy_data.get('atr_periods', 14),
            atr_multiplier=strategy_data.get('atr_multiplier', 1.5),

            # Hybrid strategy parameters
            prefer_delta=strategy_data.get('prefer_delta', True),
            fallback_to_prev_month=strategy_data.get('fallback_to_prev_month', True),

            # PHASE 1 IMPROVEMENTS: Premium quality controls
            enable_premium_filters=strategy_data.get('enable_premium_filters', True),
            min_premium_per_lot=strategy_data.get('min_premium_per_lot', 12000),
            min_premium_per_leg=strategy_data.get('min_premium_per_leg', 4000)
        )
        
        self.logger.info(f"Created strategy config for {config.test_stock}")
        return config
    
    def create_backtest_config(self, config_data: Dict[str, Any], 
                             num_stocks: int = 1) -> BacktestConfig:
        """
        Create BacktestConfig object from configuration data
        
        Args:
            config_data: Configuration dictionary
            num_stocks: Number of stocks being traded (for capital calculation)
            
        Returns:
            BacktestConfig object
            
        Raises:
            ConfigValidationError: If configuration is invalid
        """
        self.validate_backtest_config(config_data)
        
        backtest_data = config_data.get('backtest', {})
        strategy_data = config_data.get('strategy', {})
        
        # Use strategy's total capital as default, fallback to calculated value
        strategy_total_capital = strategy_data.get('total_capital', 5000000)  # 50 lakhs default
        base_capital_per_stock = 200000  # Default 2 lakhs per stock  
        calculated_capital = num_stocks * base_capital_per_stock
        
        # Use strategy total capital unless explicitly overridden in backtest config
        default_capital = strategy_total_capital if strategy_total_capital > 0 else calculated_capital
        
        config = BacktestConfig(
            initial_capital=backtest_data.get('initial_capital', default_capital),
            commission_per_trade=backtest_data.get('commission_per_trade', 20.0),
            commission_rate=backtest_data.get('commission_rate', 0.0005),
            enable_risk_checks=backtest_data.get('enable_risk_checks', True),
            slippage_bps=backtest_data.get('slippage_bps', 2),
            max_positions=backtest_data.get('max_positions', num_stocks * 5)
        )
        
        self.logger.info(f"Created backtest config with capital: ₹{config.initial_capital:,}")
        return config
    
    def save_config(self, config_data: Dict[str, Any], config_file: str) -> str:
        """
        Save configuration to YAML file
        
        Args:
            config_data: Configuration dictionary to save
            config_file: Name of config file to save
            
        Returns:
            Path to saved file
        """
        config_path = self.config_dir / config_file
        
        # Ensure config directory exists
        self.config_dir.mkdir(parents=True, exist_ok=True)
        
        with open(config_path, 'w', encoding='utf-8') as f:
            yaml.dump(config_data, f, default_flow_style=False, indent=2)
        
        self.logger.info(f"Saved configuration to: {config_path}")
        return str(config_path)
    
    def create_parallel_config(self, config_data: Dict[str, Any]) -> ParallelConfig:
        """
        Create ParallelConfig object from configuration data
        
        Args:
            config_data: Configuration dictionary
            
        Returns:
            ParallelConfig object
        """
        parallel_data = config_data.get('parallel', {})
        
        config = ParallelConfig(
            enabled=parallel_data.get('enabled', True),
            max_workers=parallel_data.get('max_workers', 4),
            batch_size=parallel_data.get('batch_size', 5),
            enable_progress_tracking=parallel_data.get('enable_progress_tracking', True)
        )
        
        self.logger.info(f"Created parallel config - Workers: {config.max_workers}, Batch: {config.batch_size}")
        return config
    
    def list_available_configs(self) -> List[str]:
        """
        List all available YAML config files
        
        Returns:
            List of config file names
        """
        if not self.config_dir.exists():
            return []
        
        config_files = []
        for file_path in self.config_dir.glob("*.yaml"):
            config_files.append(file_path.name)
        
        return sorted(config_files)


def load_middle_way_config(config_file: str = "middle_way_config.yaml") -> tuple[MiddleWayConfig, BacktestConfig, ParallelConfig]:
    """
    Convenience function to load Middle Way strategy configuration
    
    Args:
        config_file: Name of config file to load (can be relative path)
        
    Returns:
        Tuple of (MiddleWayConfig, BacktestConfig, ParallelConfig)
        
    Raises:
        ConfigValidationError: If configuration is invalid
        FileNotFoundError: If config file doesn't exist
    """
    # Handle relative paths from current working directory
    if "/" in config_file:
        # If path contains directory separator, use as-is and extract directory
        config_path = Path(config_file)
        config_dir = config_path.parent
        config_filename = config_path.name
        loader = ConfigLoader(str(config_dir))
    else:
        # Just filename, use default config directory
        loader = ConfigLoader()
        config_filename = config_file
    
    config_data = loader.load_yaml_config(config_filename)
    
    strategy_config = loader.create_strategy_config(config_data)
    
    # Determine number of stocks for backtest config
    num_stocks = len(strategy_config.stock_list)
    backtest_config = loader.create_backtest_config(config_data, num_stocks)
    
    # Create parallel config
    parallel_config = loader.create_parallel_config(config_data)
    
    return strategy_config, backtest_config, parallel_config