"""
Middle Way Strategy Implementation

A short strangle strategy with trend-following adjustments. This strategy:
1. Enters short strangles based on previous month's range at the start of each month
2. Monitors for breakouts and adjusts positions accordingly
3. Includes NIFTY hedge to manage portfolio risk
4. Uses strict risk management with stop-loss and profit targets

Starting with single stock implementation for validation before scaling to full portfolio.
"""

from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import List, Dict, Optional, Any, Tuple
from enum import Enum
import logging

from ..core.strategy import Strategy, TradingSignal, StrategyResult, SignalAction, OptionType


class PositionType(Enum):
    """Types of positions in Middle Way strategy."""
    STRANGLE = "strangle"        # Initial short strangle
    BULLISH = "bullish"         # Short put only (after upside breakout)
    BEARISH = "bearish"         # Short call only (after downside breakout)
    HEDGE = "hedge"             # Long NIFTY strangle


class BreakoutDirection(Enum):
    """Direction of breakout from initial range."""
    UPSIDE = "upside"
    DOWNSIDE = "downside"
    NONE = "none"


@dataclass
class MiddleWayConfig:
    """Configuration parameters for Middle Way strategy."""
    
    # Single stock for testing (will scale to full list later)
    test_stock: str = "RELIANCE"
    
    # Full stock list for future scaling
    stock_list: List[str] = field(default_factory=lambda: [
        "HDFCBANK", "ICICIBANK", "RELIANCE", "INFY", "BHARTIARTL",
        "LT", "ITC", "TCS", "SBIN", "AXISBANK", "KOTAKBANK", "M&M",
        "HINDUNILVR", "BAJFINANCE", "ZOMATO", "MARUTI", "SUNPHARMA",
        "NTPC", "HCLTECH", "ULTRACEMCO", "TITAN", "TATAMOTORS",
        "BEL", "TATASTEEL", "POWERGRID", "WIPRO"
    ])
    
    # Capital allocation
    total_capital: float = 5000000  # 50 lakhs
    capital_per_stock: float = 200000  # 2 lakhs per stock
    
    # Risk parameters
    portfolio_stop_loss_pct: float = 0.02  # 2% of total capital
    position_profit_target_pct: float = 0.80  # 80% of premium collected
    
    # Hedge parameters
    hedge_symbol: str = "NIFTY"
    hedge_otm_pct: float = 0.04  # 4% OTM for NIFTY hedge
    
    # Adjustment constraints
    max_adjustments_per_stock: int = 2
    min_days_between_adjustments: int = 1
    
    # Exit timing
    exit_days_before_expiry: int = 1  # Exit T-1 day before expiry
    
    # Leg-level profit booking
    enable_leg_profit_booking: bool = True
    leg_profit_target_pct: float = 0.80  # Book profit when 80% of max profit captured
    
    # Adjustment trigger buffer (updated to use new Phase 1 improvement)
    adjustment_trigger_buffer_pct: float = 0.10  # 10% buffer before triggering adjustments
    
    # Premium threshold configuration
    min_leg_premium_pct: float = 0.05  # Skip leg if premium < 5% of total
    skip_low_premium_legs: bool = True  # Enable/disable skipping low premium legs
    
    # Position sizing configuration
    lots_per_stock_position: int = 1  # Number of lots per stock position
    lots_per_hedge_position: int = 1  # Number of lots for NIFTY hedge
    
    # Margin configuration
    margin_percentage: float = 0.25  # 25% of exposure (notional value)
    
    # Adjustment strike configuration
    adjustment_strike_offset_pct: float = 0.00  # 0% = ATM, 0.05 = 5% OTM for adjustments
    
    # Leg-level stop loss configuration
    enable_leg_stop_loss: bool = False  # Enable leg-level stop loss
    leg_stop_loss_pct: float = 2.00  # 200% of premium = stop loss trigger
    
    # HEDGE: NIFTY hedge configuration
    enable_hedge: bool = True  # Enable NIFTY hedge strategy
    hedge_rebalance_frequency: str = "monthly"  # Frequency of hedge rebalancing
    hedge_exit_days_before_expiry: int = 1  # Exit hedge T-1 before expiry
    hedge_stop_loss_pct: float = 0.80  # Exit hedge at 80% loss to prevent excessive drag

    # DIRECTIONAL HEDGE REBALANCING: Advanced hedge management
    enable_directional_hedge_rebalancing: bool = True  # Enable directional hedge rebalancing
    enable_immediate_hedge_rebalancing: bool = True    # Enable immediate rebalancing on position exits
    directional_rebalance_threshold_pct: float = 0.25  # 25% difference triggers directional rebalancing
    immediate_rebalance_threshold_lots: int = 1        # Minimum lot difference for immediate rebalancing
    enable_leg_exit_hedge_rebalancing: bool = True     # Enable rebalancing on individual leg exits
    hedge_coverage_ratio: float = 1.0                  # Hedge coverage ratio (1.0 = 100% coverage)
    max_hedge_lots_per_leg: int = 20                   # Maximum hedge lots per CALL/PUT leg

    # ENTRY STRATEGY: Configurable strike selection methods
    entry_strategy: str = "prev_month_range"  # Available: "prev_month_range", "delta_based", "fixed_otm", "atr_based", "hybrid"

    # Delta-based strategy parameters
    target_call_delta: float = 0.30  # 30-delta for call options
    target_put_delta: float = 0.30   # 30-delta for put options (will be -0.30 in calculations)

    # Fixed OTM strategy parameters
    call_otm_pct: float = 0.05  # 5% OTM for call options
    put_otm_pct: float = 0.05   # 5% OTM for put options

    # ATR-based strategy parameters
    atr_periods: int = 14        # Number of periods for ATR calculation
    atr_multiplier: float = 1.5  # ATR multiplier for strike placement

    # Hybrid strategy parameters
    prefer_delta: bool = True           # Prefer delta-based when available
    fallback_to_prev_month: bool = True # Fallback to prev month range if delta fails

    # Phase 1 improvements
    min_premium_per_lot: float = 12000       # Minimum ₹12K total premium per lot
    min_premium_per_leg: float = 4000        # Minimum ₹4K premium per individual leg
    enable_premium_filters: bool = True      # Enable premium quality filters


@dataclass
class PositionState:
    """Tracks the state of a position in the Middle Way strategy."""
    
    symbol: str
    entry_date: date
    expiry: date
    position_type: PositionType
    
    # Strike and premium information
    call_strike: Optional[float] = None
    put_strike: Optional[float] = None
    call_premium: Optional[float] = None
    put_premium: Optional[float] = None
    
    # Position tracking
    call_quantity: int = 0  # Negative for short positions
    put_quantity: int = 0   # Negative for short positions
    lot_size: int = 1  # Cached lot size for the symbol (fetched once at entry)
    
    # Strategy state
    adjustment_count: int = 0
    last_adjustment_date: Optional[date] = None
    entry_spot_price: float = 0.0
    
    # Current market prices (updated daily)
    current_spot_price: float = 0.0
    current_call_premium: Optional[float] = None
    current_put_premium: Optional[float] = None
    
    # Financial tracking
    margin_deployed: float = 0.0
    exposure: float = 0.0  # Total notional value (lot_size × quantity × spot_price)
    realized_pnl: float = 0.0
    unrealized_pnl: float = 0.0
    total_commissions: float = 0.0  # Track commission costs for this position
    cumulative_realized_pnl: float = 0.0  # Cumulative P&L across all adjustments

    # 🆕 Enhanced cost basis tracking for multiple entries
    call_total_cost_basis: float = 0.0  # Total amount invested in call positions
    put_total_cost_basis: float = 0.0   # Total amount invested in put positions
    call_weighted_avg_price: Optional[float] = None  # Weighted average entry price for calls
    put_weighted_avg_price: Optional[float] = None   # Weighted average entry price for puts

    # Track multiple entries for audit trail
    call_entries: List[Dict[str, Any]] = field(default_factory=list)  # [{date, strike, price, quantity, cost}]
    put_entries: List[Dict[str, Any]] = field(default_factory=list)   # [{date, strike, price, quantity, cost}]
    
    # P&L tracking by leg
    call_pnl: float = 0.0  # Final P&L for call leg
    put_pnl: float = 0.0   # Final P&L for put leg
    final_pnl: float = 0.0 # Total final P&L including commissions
    
    # Daily P&L tracking
    daily_pnl_history: List[Dict[str, Any]] = field(default_factory=list)
    
    # Original range for breakout detection
    prev_month_high: Optional[float] = None
    prev_month_low: Optional[float] = None
    
    # Metadata
    metadata: Dict[str, Any] = field(default_factory=dict)

    def add_call_entry(self, entry_date: date, strike: float, price: float, quantity: int, lot_size: int) -> None:
        """Add a new call entry and update weighted average cost basis."""
        entry_cost = price * quantity * lot_size

        # Store entry for audit trail
        self.call_entries.append({
            'date': entry_date,
            'strike': strike,
            'price': price,
            'quantity': quantity,
            'lot_size': lot_size,
            'cost': entry_cost
        })

        # Update total cost basis
        self.call_total_cost_basis += entry_cost

        # Update total quantity (for hedge positions, quantity is positive)
        self.call_quantity += quantity

        # Recalculate weighted average price
        if self.call_quantity > 0:
            self.call_weighted_avg_price = self.call_total_cost_basis / (self.call_quantity * lot_size)

    def add_put_entry(self, entry_date: date, strike: float, price: float, quantity: int, lot_size: int) -> None:
        """Add a new put entry and update weighted average cost basis."""
        entry_cost = price * quantity * lot_size

        # Store entry for audit trail
        self.put_entries.append({
            'date': entry_date,
            'strike': strike,
            'price': price,
            'quantity': quantity,
            'lot_size': lot_size,
            'cost': entry_cost
        })

        # Update total cost basis
        self.put_total_cost_basis += entry_cost

        # Update total quantity (for hedge positions, quantity is positive)
        self.put_quantity += quantity

        # Recalculate weighted average price
        if self.put_quantity > 0:
            self.put_weighted_avg_price = self.put_total_cost_basis / (self.put_quantity * lot_size)

    def get_call_cost_basis_summary(self) -> str:
        """Get formatted summary of call cost basis for logging."""
        if not self.call_entries:
            return "No call entries"

        summary = f"Call Cost Basis: {len(self.call_entries)} entries, Total: ₹{self.call_total_cost_basis:,.0f}, "
        summary += f"Avg Price: ₹{self.call_weighted_avg_price:.2f}, Quantity: {self.call_quantity}"
        return summary

    def get_put_cost_basis_summary(self) -> str:
        """Get formatted summary of put cost basis for logging."""
        if not self.put_entries:
            return "No put entries"

        summary = f"Put Cost Basis: {len(self.put_entries)} entries, Total: ₹{self.put_total_cost_basis:,.0f}, "
        summary += f"Avg Price: ₹{self.put_weighted_avg_price:.2f}, Quantity: {self.put_quantity}"
        return summary


class MiddleWayStrategy(Strategy):
    """
    Middle Way Strategy Implementation.
    
    This strategy implements a systematic approach to options trading:
    1. Monthly entry based on previous month's high/low
    2. Short strangle at range extremes
    3. Breakout-based adjustments with limits
    4. Strict risk management and profit targets
    """
    
    def __init__(self, config: MiddleWayConfig = None, **kwargs):
        """
        Initialize Middle Way Strategy.
        
        Args:
            config: Strategy configuration object
            **kwargs: Additional parameters
        """
        super().__init__(name="MiddleWayStrategy", **kwargs)
        
        self.strategy_config = config or MiddleWayConfig()
        self.logger = logging.getLogger(__name__)
        
        # Position tracking
        self.positions: Dict[str, PositionState] = {}
        self.hedge_position: Optional[PositionState] = None
        
        # Strategy state
        self.current_month = None
        self.entries_this_month = {}  # Track entries per stock
        
        # Performance tracking
        self.monthly_pnl = {}
        self.total_trades = 0
        self.winning_trades = 0

        # Enhanced monthly tracking
        self.monthly_stats = {}  # Detailed monthly statistics
        self.completed_positions = []  # Store completed positions for analysis

        # Rejection tracking for HTML reports
        self.rejection_log = {}  # Daily rejection entries for HTML reporting

        # Enhanced hedge tracking for dynamic rebalancing
        self.hedge_rebalance_history = {}  # Track hedge adjustments by date
        self.last_hedge_rebalance_date = None  # Prevent excessive rebalancing
    
    def get_symbols(self) -> List[str]:
        """Return symbols this strategy trades."""
        # Return full stock list for multi-stock trading
        return self.strategy_config.stock_list

    def get_current_positions(self, symbol: str = None) -> List[Any]:
        """
        Get current positions for the strategy, including hedge positions.

        Args:
            symbol: Optional symbol filter

        Returns:
            List of current positions including hedge positions
        """
        all_positions = []

        # Add regular stock positions
        for position in self.positions.values():
            if symbol is None or position.symbol == symbol:
                all_positions.append(position)

        # Add hedge position if it exists
        if self.hedge_position and (symbol is None or self.hedge_position.symbol == symbol):
            all_positions.append(self.hedge_position)

        return all_positions
    
    def on_initialize(self) -> None:
        """Strategy-specific initialization."""
        self.logger.info(f"Initializing Middle Way Strategy")
        self.logger.info(f"Trading symbols: {', '.join(self.strategy_config.stock_list)}")
        self.logger.info(f"Capital per stock: ₹{self.strategy_config.capital_per_stock}")

        # Log directional hedge rebalancing configuration
        if self.strategy_config.enable_hedge:
            self.logger.info(f"🛡️  HEDGE CONFIGURATION:")
            self.logger.info(f"  ├─ Basic Hedge: {'✅ ENABLED' if self.strategy_config.enable_hedge else '❌ DISABLED'}")
            self.logger.info(f"  ├─ Directional Rebalancing: {'✅ ENABLED' if self.strategy_config.enable_directional_hedge_rebalancing else '❌ DISABLED'}")
            self.logger.info(f"  ├─ Immediate Rebalancing: {'✅ ENABLED' if self.strategy_config.enable_immediate_hedge_rebalancing else '❌ DISABLED'}")
            self.logger.info(f"  ├─ Leg Exit Rebalancing: {'✅ ENABLED' if self.strategy_config.enable_leg_exit_hedge_rebalancing else '❌ DISABLED'}")
            self.logger.info(f"  ├─ Coverage Ratio: {self.strategy_config.hedge_coverage_ratio:.1%}")
            self.logger.info(f"  ├─ Directional Threshold: {self.strategy_config.directional_rebalance_threshold_pct:.1%}")
            self.logger.info(f"  ├─ Immediate Threshold: {self.strategy_config.immediate_rebalance_threshold_lots} lots")
            self.logger.info(f"  └─ Max Lots Per Leg: {self.strategy_config.max_hedge_lots_per_leg}")
        else:
            self.logger.info(f"🛡️  HEDGE: ❌ DISABLED")
    
    def generate_signals(self, current_date: date, symbols: List[str]) -> StrategyResult:
        """
        Main signal generation logic for Middle Way strategy.
        
        Args:
            current_date: Current trading date
            symbols: List of symbols to analyze
            
        Returns:
            StrategyResult with trading signals
        """
        signals = []
        analytics = {}
        
        try:
            # Check if we're in a new month
            current_month_key = (current_date.year, current_date.month)
            if self.current_month != current_month_key:
                self._on_new_month(current_date)
                self.current_month = current_month_key
                self.entries_this_month = {}  # Reset entries for all stocks
            
            # Generate signals for each symbol
            for symbol in symbols:
                symbol_signals = self._generate_symbol_signals(symbol, current_date)
                signals.extend(symbol_signals)
                
                # Add analytics for this symbol
                analytics[symbol] = self._get_symbol_analytics(symbol, current_date)
            
            # Check hedge signals
            hedge_signals = self._generate_hedge_signals(current_date)
            signals.extend(hedge_signals)
            
            # Add any rejection entries for this date to analytics
            if current_date.isoformat() in self.rejection_log:
                for symbol, rejection_data in self.rejection_log[current_date.isoformat()].items():
                    if symbol not in analytics:
                        analytics[symbol] = {}
                    analytics[symbol].update(rejection_data)

            # Update position analytics
            analytics['portfolio'] = self._get_portfolio_analytics(current_date)

            return StrategyResult(
                signals=signals,
                analytics=analytics,
                metadata={'strategy': 'MiddleWay', 'date': current_date}
            )
            
        except Exception as e:
            self.logger.error(f"Error generating signals for {current_date}: {e}")
            return StrategyResult(signals=[], analytics={'error': str(e)})
    
    def _on_new_month(self, current_date: date) -> None:
        """Handle new month initialization."""
        self.logger.info(f"New month detected: {current_date.strftime('%B %Y')}")

        # Log comprehensive month-end summary before resetting
        if self.current_month and hasattr(self, 'entries_this_month'):
            self._log_monthly_position_summary(current_date)

        # Log monthly summary for previous month
        if self.current_month:
            self._log_monthly_summary(current_date)

        # Reset monthly tracking
        self.entries_this_month = {}  # Reset entries for all stocks
    
    def _generate_symbol_signals(self, symbol: str, current_date: date) -> List[TradingSignal]:
        """Generate signals for a specific symbol."""
        signals = []
        
        try:
            # Check if we should enter new positions
            if symbol not in self.entries_this_month:
                should_enter, rejection_reason = self._should_enter_new_position(symbol, current_date)

                if should_enter:
                    entry_signals = self._generate_entry_signals(symbol, current_date)
                    signals.extend(entry_signals)
                    self.entries_this_month[symbol] = True

                    # Log successful entry attempt
                    self.logger.info(f"📈 ENTRY ATTEMPT: {symbol} | {rejection_reason}")
                else:
                    # Log rejection with detailed reason
                    self.logger.warning(f"❌ ENTRY REJECTED: {symbol} | Reason: {rejection_reason} | Date: {current_date}")

                    # Mark as attempted to avoid repeated rejections and store for HTML report
                    self.entries_this_month[symbol] = f"REJECTED: {rejection_reason}"

                    # Store rejection for HTML report visibility
                    self._store_rejection(symbol, current_date, rejection_reason)
            
            # Update existing positions with current market prices
            if symbol in self.positions:
                position = self.positions[symbol]
                self._update_position_mtm(position, current_date)
                
                # Check for adjustments or exits
                position_signals = self._check_existing_position(symbol, current_date)
                signals.extend(position_signals)
        
        except Exception as e:
            self.logger.error(f"Error generating signals for {symbol}: {e}")
        
        return signals
    
    def _should_enter_new_position(self, symbol: str, current_date: date) -> Tuple[bool, str]:
        """Check if we should enter a new position.

        Returns:
            Tuple[bool, str]: (should_enter, rejection_reason)
        """

        # Don't enter if we already have a position
        if symbol in self.positions:
            return False, "Existing position already active"

        # Only enter on first few trading days of the month
        month_start = date(current_date.year, current_date.month, 1)
        trading_dates = self.data_manager.get_trading_dates(month_start, current_date)

        if len(trading_dates) > 3:  # Only enter in first 3 trading days
            return False, f"Entry window closed - Day {len(trading_dates)} of month (limit: 3 days)"

        # Check if we have sufficient data for previous month
        prev_high, prev_low = self.data_manager.get_previous_month_range(symbol, current_date)
        if not prev_high or not prev_low:
            return False, "Missing previous month high/low data"

        return True, "Entry conditions met"
    
    def _generate_entry_signals(self, symbol: str, current_date: date) -> List[TradingSignal]:
        """Generate entry signals using the configured entry strategy."""
        signals = []

        try:
            # Dispatch to the appropriate entry strategy
            entry_strategy = self.strategy_config.entry_strategy.lower()

            if entry_strategy == "prev_month_range":
                signals = self._generate_entry_signals_prev_month_range(symbol, current_date)
            elif entry_strategy == "delta_based":
                signals = self._generate_entry_signals_delta_based(symbol, current_date)
            elif entry_strategy == "fixed_otm":
                signals = self._generate_entry_signals_fixed_otm(symbol, current_date)
            elif entry_strategy == "atr_based":
                signals = self._generate_entry_signals_atr_based(symbol, current_date)
            elif entry_strategy == "hybrid":
                signals = self._generate_entry_signals_hybrid(symbol, current_date)
            else:
                self.logger.warning(f"Unknown entry strategy: {entry_strategy}, falling back to prev_month_range")
                signals = self._generate_entry_signals_prev_month_range(symbol, current_date)

            # Apply premium filters if enabled
            if self.strategy_config.enable_premium_filters and signals:
                signals = self._apply_premium_filters(signals, symbol, current_date)

        except Exception as e:
            self.logger.error(f"Error generating entry signals for {symbol}: {e}")

        return signals

    def _generate_entry_signals_prev_month_range(self, symbol: str, current_date: date) -> List[TradingSignal]:
        """Generate entry signals using previous month's high and low (current implementation)."""
        signals = []

        try:
            # Get previous month's high and low
            prev_high, prev_low = self.data_manager.get_previous_month_range(symbol, current_date)
            
            # Get current month's expiry
            expiry = self.data_manager.get_monthly_expiry(current_date.year, current_date.month)
            if not expiry:
                self.logger.error(f"Cannot get expiry for {current_date}")
                return signals
            
            # Get current spot price
            spot_price = self.data_manager.get_stock_price(symbol, current_date)
            if not spot_price:
                self.logger.error(f"Cannot get spot price for {symbol}")
                return signals
            
            # Find closest strikes to previous month's high and low
            call_strike = self.data_manager.find_closest_strike(symbol, prev_high, expiry, current_date)
            put_strike = self.data_manager.find_closest_strike(symbol, prev_low, expiry, current_date)
            
            if not call_strike or not put_strike:
                self.logger.error(f"Cannot find strikes for {symbol}")
                return signals
            
            # Ensure call strike is ATM or OTM (never ITM when selling)
            if call_strike < spot_price:
                self.logger.warning(f"Call strike {call_strike} is ITM (spot: {spot_price}), finding ATM/OTM strike")
                # Find the nearest strike >= spot_price (ATM or OTM)
                atm_strike = self.data_manager.get_atm_strike(symbol, expiry, current_date)
                if atm_strike and atm_strike >= spot_price:
                    call_strike = atm_strike
                    self.logger.info(f"Adjusted call strike to ATM: {call_strike}")
                else:
                    # Fallback: use get_typical_strikes to find available strikes
                    from nse_options.utils import get_typical_strikes
                    try:
                        strikes = get_typical_strikes(symbol, spot_price)
                        if strikes:
                            otm_strikes = [s for s in strikes if s >= spot_price]
                            if otm_strikes:
                                call_strike = min(otm_strikes)
                                self.logger.info(f"Adjusted call strike to OTM: {call_strike}")
                            else:
                                self.logger.error(f"No ATM/OTM call strikes available for {symbol}")
                                return signals
                        else:
                            self.logger.error(f"No strikes data available for {symbol}")
                            return signals
                    except Exception as e:
                        self.logger.error(f"Failed to get strikes for {symbol}: {e}")
                        return signals
            
            # Ensure put strike is ATM or OTM (never ITM when selling)
            if put_strike > spot_price:
                self.logger.warning(f"Put strike {put_strike} is ITM (spot: {spot_price}), finding ATM/OTM strike")
                # Find the nearest strike <= spot_price (ATM or OTM)
                atm_strike = self.data_manager.get_atm_strike(symbol, expiry, current_date)
                if atm_strike and atm_strike <= spot_price:
                    put_strike = atm_strike
                    self.logger.info(f"Adjusted put strike to ATM: {put_strike}")
                else:
                    # Fallback: use get_typical_strikes to find available strikes
                    from nse_options.utils import get_typical_strikes
                    try:
                        strikes = get_typical_strikes(symbol, spot_price)
                        if strikes:
                            otm_strikes = [s for s in strikes if s <= spot_price]
                            if otm_strikes:
                                put_strike = max(otm_strikes)
                                self.logger.info(f"Adjusted put strike to OTM: {put_strike}")
                            else:
                                self.logger.error(f"No ATM/OTM put strikes available for {symbol}")
                                return signals
                        else:
                            self.logger.error(f"No strikes data available for {symbol}")
                            return signals
                    except Exception as e:
                        self.logger.error(f"Failed to get strikes for {symbol}: {e}")
                        return signals
            
            # Get option prices
            call_price = self.data_manager.get_option_price(symbol, call_strike, expiry, "call", current_date)
            put_price = self.data_manager.get_option_price(symbol, put_strike, expiry, "put", current_date)
            
            if not call_price or not put_price:
                self.logger.warning(f"Cannot get option prices for {symbol}, using estimated prices")
                # Use rough estimation if option prices not available
                call_price = call_price or max(10, (spot_price - call_strike) * 0.1)
                put_price = put_price or max(10, (put_strike - spot_price) * 0.1)
            
            # Calculate position size
            lot_size = self.data_manager.get_lot_size(symbol, current_date)
            total_premium = call_price + put_price
            # Use configured lot size instead of capital-based calculation
            quantity = self.strategy_config.lots_per_stock_position
            
            # Check premium thresholds if enabled
            final_call_price = call_price
            final_put_price = put_price
            skip_call = False
            skip_put = False
            
            if self.strategy_config.skip_low_premium_legs:
                min_premium_threshold = total_premium * self.strategy_config.min_leg_premium_pct
                
                if call_price < min_premium_threshold:
                    self.logger.info(f"Skipping call leg: premium ₹{call_price:.2f} < threshold ₹{min_premium_threshold:.2f}")
                    skip_call = True
                    final_call_price = None
                    call_strike = None
                
                if put_price < min_premium_threshold:
                    self.logger.info(f"Skipping put leg: premium ₹{put_price:.2f} < threshold ₹{min_premium_threshold:.2f}")
                    skip_put = True
                    final_put_price = None
                    put_strike = None
                
                # If both legs are skipped, don't enter
                if skip_call and skip_put:
                    self.logger.warning(f"Both legs below premium threshold, skipping entry for {symbol}")
                    return signals
                
                # Recalculate total premium for actual legs
                total_premium = (final_call_price or 0) + (final_put_price or 0)
            
            # Calculate proper margin as 25% of exposure and premium collected
            exposure = lot_size * quantity * spot_price
            margin_deployed = exposure * self.strategy_config.margin_percentage
            premium_collected = total_premium * lot_size * quantity
            
            # Create position state
            position = PositionState(
                symbol=symbol,
                entry_date=current_date,
                expiry=expiry,
                position_type=PositionType.STRANGLE,
                call_strike=call_strike,
                put_strike=put_strike,
                call_premium=final_call_price,
                put_premium=final_put_price,
                call_quantity=-quantity if not skip_call else 0,  # Short position or 0 if skipped
                put_quantity=-quantity if not skip_put else 0,   # Short position or 0 if skipped
                lot_size=lot_size,  # Cache lot size for reuse throughout position lifetime
                entry_spot_price=spot_price,
                current_spot_price=spot_price,  # Initialize current prices
                current_call_premium=final_call_price,
                current_put_premium=final_put_price,
                margin_deployed=margin_deployed,
                exposure=exposure,  # Store exposure for ROI calculations
                prev_month_high=prev_high,
                prev_month_low=prev_low
            )
            
            # Store premium collected for profit target calculation
            position.metadata['premium_collected'] = premium_collected
            
            self.positions[symbol] = position
            
            # Generate sell signals for non-skipped legs only
            if not skip_call and call_strike:
                call_signal = TradingSignal(
                    symbol=symbol,
                    strike=call_strike,
                    expiry=expiry,
                    option_type=OptionType.CALL,
                    action=SignalAction.SELL,
                    quantity=quantity,
                    reason=f"Middle Way entry: Sell call at prev month high ₹{prev_high}",
                    metadata={'position_type': 'strangle_entry', 'leg': 'call'}
                )
                signals.append(call_signal)
            
            if not skip_put and put_strike:
                put_signal = TradingSignal(
                    symbol=symbol,
                    strike=put_strike,
                    expiry=expiry,
                    option_type=OptionType.PUT,
                    action=SignalAction.SELL,
                    quantity=quantity,
                    reason=f"Middle Way entry: Sell put at prev month low ₹{prev_low}",
                    metadata={'position_type': 'strangle_entry', 'leg': 'put'}
                )
                signals.append(put_signal)
            
            # Enhanced entry logging
            total_call_premium = (final_call_price * quantity * lot_size) if not skip_call else 0
            total_put_premium = (final_put_price * quantity * lot_size) if not skip_put else 0
            total_premium_collected = total_call_premium + total_put_premium
            
            self.logger.info(f"📈 ENTRY: {symbol} Strangle | Spot: ₹{spot_price:.2f} | Prev Range: ₹{prev_low:.0f}-₹{prev_high:.0f} | Lot Size: {lot_size}")
            
            if not skip_call and call_strike:
                self.logger.info(f"  ├─ SELL Call@{call_strike} x{quantity} @ ₹{final_call_price:.2f} (Premium: ₹{total_call_premium:,.0f})")
            else:
                self.logger.info(f"  ├─ SKIPPED Call@{call_strike or 'N/A'} - Premium too low (₹{call_price:.2f})")
            
            if not skip_put and put_strike:
                self.logger.info(f"  ├─ SELL Put@{put_strike} x{quantity} @ ₹{final_put_price:.2f} (Premium: ₹{total_put_premium:,.0f})")
            else:
                self.logger.info(f"  ├─ SKIPPED Put@{put_strike or 'N/A'} - Premium too low (₹{put_price:.2f})")
            
            self.logger.info(f"  └─ Premium: ₹{total_premium_collected:,.0f} | Margin: ₹{position.margin_deployed:,.0f} | Exposure: ₹{exposure:,.0f} | Expiry: {expiry}")
            
        except Exception as e:
            self.logger.error(f"Error generating entry signals for {symbol}: {e}")

        return signals

    def _generate_entry_signals_delta_based(self, symbol: str, current_date: date) -> List[TradingSignal]:
        """Generate entry signals using delta-based strike selection."""
        signals = []

        try:
            # Get current month's expiry
            expiry = self.data_manager.get_monthly_expiry(current_date.year, current_date.month)
            if not expiry:
                self.logger.error(f"Cannot get expiry for {current_date}")
                return signals

            # Get current spot price
            spot_price = self.data_manager.get_stock_price(symbol, current_date)
            if not spot_price:
                self.logger.error(f"Cannot get spot price for {symbol}")
                return signals

            # Try to find strikes based on target deltas using actual delta calculation
            target_call_delta = self.strategy_config.target_call_delta
            target_put_delta = self.strategy_config.target_put_delta  # Keep positive, we'll handle sign in calculation

            call_strike = None
            put_strike = None
            call_price = None
            put_price = None
            delta_calculation_successful = False

            # Method 1: Use actual delta calculation from NSE options library
            try:
                self.logger.info(f"Attempting delta-based strike calculation for {symbol}: {target_call_delta:.0%} delta")

                # Calculate call option delta strikes
                call_result = self.data_manager.get_delta_strikes(
                    symbol=symbol,
                    as_of_date=current_date,
                    target_delta=target_call_delta,
                    expiry=expiry
                )

                # Calculate put option delta strikes (put deltas are negative)
                put_result = self.data_manager.get_delta_strikes(
                    symbol=symbol,
                    as_of_date=current_date,
                    target_delta=-target_put_delta,  # Negative for put delta
                    expiry=expiry
                )

                if call_result and put_result:
                    # Extract strikes and premiums from delta calculation
                    call_strike = call_result['call_option']['strike']
                    call_price = call_result['call_option']['premium']
                    put_strike = put_result['put_option']['strike']
                    put_price = put_result['put_option']['premium']

                    # Log successful delta calculation
                    actual_call_delta = call_result['call_option'].get('delta', target_call_delta)
                    actual_put_delta = put_result['put_option'].get('delta', -target_put_delta)

                    self.logger.info(f"✅ Delta calculation successful for {symbol}:")
                    self.logger.info(f"  ├─ Call: {call_strike} @ ₹{call_price:.2f} (Target: {target_call_delta:.0%}, Actual: {actual_call_delta:.0%})")
                    self.logger.info(f"  └─ Put: {put_strike} @ ₹{put_price:.2f} (Target: {-target_put_delta:.0%}, Actual: {actual_put_delta:.0%})")

                    delta_calculation_successful = True
                else:
                    self.logger.warning(f"Delta calculation returned incomplete results for {symbol}")

            except Exception as e:
                self.logger.warning(f"Delta calculation failed for {symbol}: {e}")

            # Method 2: Fallback to approximation if delta calculation failed
            if not delta_calculation_successful:
                self.logger.info(f"Using approximation method for {symbol}")

                # Approximate OTM percentage for target delta options
                approx_otm_pct = 0.07  # ~7% OTM for 30-delta options

                call_target_price = spot_price * (1 + approx_otm_pct)
                put_target_price = spot_price * (1 - approx_otm_pct)

                call_strike = self.data_manager.find_closest_strike(symbol, call_target_price, expiry, current_date)
                put_strike = self.data_manager.find_closest_strike(symbol, put_target_price, expiry, current_date)

            # Method 3: Final fallback to ATM strikes if both methods failed
            if not call_strike or not put_strike:
                self.logger.warning(f"Both delta calculation and approximation failed for {symbol}, falling back to ATM")
                atm_strike = self.data_manager.get_atm_strike(symbol, expiry, current_date)
                if atm_strike:
                    # Find nearest OTM strikes
                    from nse_options.utils import get_typical_strikes
                    try:
                        strikes = get_typical_strikes(symbol, spot_price)
                        if strikes:
                            otm_calls = [s for s in strikes if s > spot_price]
                            otm_puts = [s for s in strikes if s < spot_price]
                            call_strike = min(otm_calls) if otm_calls else atm_strike
                            put_strike = max(otm_puts) if otm_puts else atm_strike
                    except:
                        call_strike = put_strike = atm_strike

            # Get option prices (only if not already retrieved from delta calculation)
            if not call_price:
                call_price = self.data_manager.get_option_price(symbol, call_strike, expiry, "call", current_date)
            if not put_price:
                put_price = self.data_manager.get_option_price(symbol, put_strike, expiry, "put", current_date)

            if not call_price or not put_price:
                self.logger.warning(f"Cannot get option prices for {symbol}, using estimated prices")
                call_price = call_price or max(10, (call_strike - spot_price) * 0.05)
                put_price = put_price or max(10, (spot_price - put_strike) * 0.05)

            # Determine entry reason based on method used
            if delta_calculation_successful:
                entry_reason = f"Delta-based entry: {target_call_delta:.0%} delta options (actual delta calc)"
            else:
                entry_reason = f"Delta-based entry: ~{target_call_delta:.0%} delta options (fallback method)"

            # Use the common position creation logic
            signals = self._create_strangle_position(
                symbol, current_date, expiry, spot_price,
                call_strike, put_strike, call_price, put_price,
                entry_reason=entry_reason
            )

        except Exception as e:
            self.logger.error(f"Error generating delta-based entry signals for {symbol}: {e}")

        return signals

    def _generate_entry_signals_fixed_otm(self, symbol: str, current_date: date) -> List[TradingSignal]:
        """Generate entry signals using fixed OTM percentages."""
        signals = []

        try:
            # Get current month's expiry
            expiry = self.data_manager.get_monthly_expiry(current_date.year, current_date.month)
            if not expiry:
                self.logger.error(f"Cannot get expiry for {current_date}")
                return signals

            # Get current spot price
            spot_price = self.data_manager.get_stock_price(symbol, current_date)
            if not spot_price:
                self.logger.error(f"Cannot get spot price for {symbol}")
                return signals

            # Calculate OTM strikes
            call_otm_pct = self.strategy_config.call_otm_pct
            put_otm_pct = self.strategy_config.put_otm_pct

            call_target_price = spot_price * (1 + call_otm_pct)
            put_target_price = spot_price * (1 - put_otm_pct)

            call_strike = self.data_manager.find_closest_strike(symbol, call_target_price, expiry, current_date)
            put_strike = self.data_manager.find_closest_strike(symbol, put_target_price, expiry, current_date)

            if not call_strike or not put_strike:
                self.logger.error(f"Cannot find fixed OTM strikes for {symbol}")
                return signals

            # Get option prices
            call_price = self.data_manager.get_option_price(symbol, call_strike, expiry, "call", current_date)
            put_price = self.data_manager.get_option_price(symbol, put_strike, expiry, "put", current_date)

            if not call_price or not put_price:
                self.logger.warning(f"Cannot get option prices for {symbol}, using estimated prices")
                call_price = call_price or max(10, (call_strike - spot_price) * 0.05)
                put_price = put_price or max(10, (spot_price - put_strike) * 0.05)

            # Use the common position creation logic
            signals = self._create_strangle_position(
                symbol, current_date, expiry, spot_price,
                call_strike, put_strike, call_price, put_price,
                entry_reason=f"Fixed OTM entry: {call_otm_pct:.1%} call, {put_otm_pct:.1%} put"
            )

        except Exception as e:
            self.logger.error(f"Error generating fixed OTM entry signals for {symbol}: {e}")

        return signals

    def _generate_entry_signals_hybrid(self, symbol: str, current_date: date) -> List[TradingSignal]:
        """Generate entry signals using hybrid approach (delta preferred, fallback to prev month)."""
        signals = []

        try:
            if self.strategy_config.prefer_delta:
                # Try delta-based first
                signals = self._generate_entry_signals_delta_based(symbol, current_date)

                # If delta-based fails and fallback is enabled, try prev month range
                if not signals and self.strategy_config.fallback_to_prev_month:
                    self.logger.info(f"Delta-based entry failed for {symbol}, falling back to prev month range")
                    signals = self._generate_entry_signals_prev_month_range(symbol, current_date)
            else:
                # Try prev month range first
                signals = self._generate_entry_signals_prev_month_range(symbol, current_date)

                # If prev month fails, try delta-based
                if not signals:
                    self.logger.info(f"Prev month range entry failed for {symbol}, trying delta-based")
                    signals = self._generate_entry_signals_delta_based(symbol, current_date)

        except Exception as e:
            self.logger.error(f"Error generating hybrid entry signals for {symbol}: {e}")

        return signals

    def _generate_entry_signals_atr_based(self, symbol: str, current_date: date) -> List[TradingSignal]:
        """Generate entry signals using ATR-based strike selection."""
        signals = []

        try:
            # ATR-based implementation would require historical price data
            # For now, fallback to fixed OTM as a placeholder
            self.logger.info(f"ATR-based strategy not fully implemented, using fixed OTM for {symbol}")
            signals = self._generate_entry_signals_fixed_otm(symbol, current_date)

        except Exception as e:
            self.logger.error(f"Error generating ATR-based entry signals for {symbol}: {e}")

        return signals

    def _create_strangle_position(self, symbol: str, current_date: date, expiry: date, spot_price: float,
                                 call_strike: float, put_strike: float, call_price: float, put_price: float,
                                 entry_reason: str) -> List[TradingSignal]:
        """Common method to create strangle position and generate signals."""
        signals = []

        try:
            # Calculate position size
            lot_size = self.data_manager.get_lot_size(symbol, current_date)
            quantity = self.strategy_config.lots_per_stock_position

            # Calculate proper margin and premium
            exposure = lot_size * quantity * spot_price
            margin_deployed = exposure * self.strategy_config.margin_percentage
            total_premium = call_price + put_price
            premium_collected = total_premium * lot_size * quantity

            # Create position state
            position = PositionState(
                symbol=symbol,
                entry_date=current_date,
                expiry=expiry,
                position_type=PositionType.STRANGLE,
                call_strike=call_strike,
                put_strike=put_strike,
                call_premium=call_price,
                put_premium=put_price,
                call_quantity=-quantity,  # Short position
                put_quantity=-quantity,   # Short position
                lot_size=lot_size,
                entry_spot_price=spot_price,
                current_spot_price=spot_price,
                current_call_premium=call_price,
                current_put_premium=put_price,
                margin_deployed=margin_deployed,
                exposure=exposure
            )

            # Store premium collected for profit target calculation
            position.metadata['premium_collected'] = premium_collected

            self.positions[symbol] = position

            # Generate sell signals
            call_signal = TradingSignal(
                symbol=symbol,
                strike=call_strike,
                expiry=expiry,
                option_type=OptionType.CALL,
                action=SignalAction.SELL,
                quantity=quantity,
                reason=f"{entry_reason} - Sell call@{call_strike}",
                metadata={'position_type': 'strangle_entry', 'leg': 'call'}
            )
            signals.append(call_signal)

            put_signal = TradingSignal(
                symbol=symbol,
                strike=put_strike,
                expiry=expiry,
                option_type=OptionType.PUT,
                action=SignalAction.SELL,
                quantity=quantity,
                reason=f"{entry_reason} - Sell put@{put_strike}",
                metadata={'position_type': 'strangle_entry', 'leg': 'put'}
            )
            signals.append(put_signal)

            # Log entry details
            self.logger.info(f"📈 ENTRY: {symbol} Strangle | {entry_reason} | Spot: ₹{spot_price:.2f}")
            self.logger.info(f"  ├─ SELL Call@{call_strike} x{quantity} @ ₹{call_price:.2f} (Premium: ₹{call_price * quantity * lot_size:,.0f})")
            self.logger.info(f"  ├─ SELL Put@{put_strike} x{quantity} @ ₹{put_price:.2f} (Premium: ₹{put_price * quantity * lot_size:,.0f})")
            self.logger.info(f"  └─ Total Premium: ₹{premium_collected:,.0f} | Margin: ₹{margin_deployed:,.0f} | Exposure: ₹{exposure:,.0f}")

        except Exception as e:
            self.logger.error(f"Error creating strangle position for {symbol}: {e}")

        return signals

    def _apply_premium_filters(self, signals: List[TradingSignal], symbol: str, current_date: date) -> List[TradingSignal]:
        """Apply premium quality filters to entry signals."""
        if not signals:
            return signals

        try:
            # Get position for premium calculation
            position = self.positions.get(symbol)
            if not position:
                return signals

            # Calculate total premium per lot
            total_premium_per_lot = 0
            if position.call_premium:
                total_premium_per_lot += position.call_premium * position.lot_size
            if position.put_premium:
                total_premium_per_lot += position.put_premium * position.lot_size

            # Check minimum premium per lot
            min_premium_per_lot = self.strategy_config.min_premium_per_lot
            if total_premium_per_lot < min_premium_per_lot:
                shortfall = min_premium_per_lot - total_premium_per_lot
                shortfall_pct = (shortfall / min_premium_per_lot) * 100

                self.logger.warning(f"🚫 PREMIUM FILTER REJECTION: {symbol}")
                self.logger.warning(f"  ├─ Total Premium: ₹{total_premium_per_lot:,.0f}")
                self.logger.warning(f"  ├─ Required Minimum: ₹{min_premium_per_lot:,.0f}")
                self.logger.warning(f"  ├─ Shortfall: ₹{shortfall:,.0f} ({shortfall_pct:.1f}% below threshold)")
                self.logger.warning(f"  ├─ Call Premium: ₹{(position.call_premium * position.lot_size) if position.call_premium else 0:,.0f}")
                self.logger.warning(f"  └─ Put Premium: ₹{(position.put_premium * position.lot_size) if position.put_premium else 0:,.0f}")

                # Remove position and return empty signals
                if symbol in self.positions:
                    del self.positions[symbol]

                # Store premium filter rejection for HTML reporting
                rejection_reason = f"Premium filter: Total ₹{total_premium_per_lot:,.0f} < minimum ₹{min_premium_per_lot:,.0f} ({shortfall_pct:.1f}% below threshold)"
                self._store_rejection(symbol, current_date, rejection_reason)

                return []

            # Check individual leg minimums
            min_leg_premium = self.strategy_config.min_premium_per_leg
            filtered_signals = []

            for signal in signals:
                if signal.option_type == OptionType.CALL and position.call_premium:
                    leg_premium = position.call_premium * position.lot_size
                    if leg_premium >= min_leg_premium:
                        filtered_signals.append(signal)
                    else:
                        self.logger.info(f"Call leg filtered: {symbol} premium ₹{leg_premium:,.0f} < minimum ₹{min_leg_premium:,.0f}")
                        # Remove call from position
                        position.call_strike = None
                        position.call_premium = None
                        position.call_quantity = 0

                elif signal.option_type == OptionType.PUT and position.put_premium:
                    leg_premium = position.put_premium * position.lot_size
                    if leg_premium >= min_leg_premium:
                        filtered_signals.append(signal)
                    else:
                        self.logger.info(f"Put leg filtered: {symbol} premium ₹{leg_premium:,.0f} < minimum ₹{min_leg_premium:,.0f}")
                        # Remove put from position
                        position.put_strike = None
                        position.put_premium = None
                        position.put_quantity = 0

            # If both legs are filtered out, remove position
            if position.call_quantity == 0 and position.put_quantity == 0:
                self.logger.warning(f"Both legs filtered out for {symbol}, removing position")
                if symbol in self.positions:
                    del self.positions[symbol]

                # Store leg filter rejection for HTML reporting
                rejection_reason = f"Individual leg filter: Both legs below minimum ₹{min_leg_premium:,.0f} per leg"
                self._store_rejection(symbol, current_date, rejection_reason)

                return []

            return filtered_signals

        except Exception as e:
            self.logger.error(f"Error applying premium filters for {symbol}: {e}")
            return signals

    def _check_existing_position(self, symbol: str, current_date: date) -> List[TradingSignal]:
        """Check existing position for adjustments or exits."""
        signals = []
        position = self.positions[symbol]
        
        try:
            # Check exit conditions first
            exit_signals = self._check_exit_conditions(position, current_date)
            if exit_signals:
                signals.extend(exit_signals)
                return signals  # Exit takes priority
            
            # Check for breakouts and adjustments
            breakout_signals = self._check_breakout_adjustments(position, current_date)
            signals.extend(breakout_signals)
            
        except Exception as e:
            self.logger.error(f"Error checking position for {symbol}: {e}")
        
        return signals
    
    def _check_exit_conditions(self, position: PositionState, current_date: date) -> List[TradingSignal]:
        """Check if position should be exited."""
        signals = []
        
        try:
            # Check expiry exit (T-1) - highest priority
            days_to_expiry = (position.expiry - current_date).days
            if days_to_expiry <= self.strategy_config.exit_days_before_expiry:
                exit_signals = self._generate_exit_signals(position, current_date, "Expiry exit T-1")
                signals.extend(exit_signals)
                return signals
            
            # Check leg-level profit targets before position-level checks
            leg_exit_signals = self._check_leg_profit_targets(position, current_date)
            if leg_exit_signals:
                signals.extend(leg_exit_signals)
                # Don't return immediately - position may still exist with remaining legs
            
            # Check leg-level stop losses
            leg_stop_loss_signals = self._check_leg_stop_losses(position, current_date)
            if leg_stop_loss_signals:
                signals.extend(leg_stop_loss_signals)
                # Don't return immediately - position may still exist with remaining legs
            
            # Check position-level profit target only if we still have at least one leg
            if (position.call_quantity != 0 or position.put_quantity != 0):
                current_pnl = self._calculate_position_pnl(position, current_date)
                # Calculate profit target as percentage of premium collected
                premium_collected = position.metadata.get('premium_collected', position.margin_deployed)
                profit_target = premium_collected * self.strategy_config.position_profit_target_pct
                
                if current_pnl >= profit_target:
                    exit_signals = self._generate_exit_signals(position, current_date, 
                                                             f"Position profit target hit: ₹{current_pnl:,.0f} (Target: ₹{profit_target:,.0f})")
                    signals.extend(exit_signals)
                    return signals
            
            # Check portfolio stop loss
            total_portfolio_pnl = self._calculate_total_portfolio_pnl(current_date)
            stop_loss_limit = self.strategy_config.total_capital * self.strategy_config.portfolio_stop_loss_pct
            
            if total_portfolio_pnl <= -stop_loss_limit:
                exit_signals = self._generate_exit_signals(position, current_date, 
                                                         f"Portfolio stop loss: ₹{total_portfolio_pnl:,.0f}")
                signals.extend(exit_signals)
                return signals
            
        except Exception as e:
            self.logger.error(f"Error checking exit conditions: {e}")
        
        return signals
    
    def _check_leg_profit_targets(self, position: PositionState, current_date: date) -> List[TradingSignal]:
        """Check if individual legs have hit profit targets."""
        signals = []
        
        if not self.strategy_config.enable_leg_profit_booking:
            return signals
        
        try:
            # Check CALL leg profit
            if position.call_quantity != 0 and position.call_strike and position.call_premium:
                call_pnl, call_profit_pct = self._calculate_leg_pnl(position, "call", current_date)
                
                if call_profit_pct >= self.strategy_config.leg_profit_target_pct:
                    # Generate buy signal to close only call leg
                    call_exit = TradingSignal(
                        symbol=position.symbol,
                        strike=position.call_strike,
                        expiry=position.expiry,
                        option_type=OptionType.CALL,
                        action=SignalAction.BUY,
                        quantity=abs(position.call_quantity),
                        reason=f"Call leg profit {call_profit_pct:.0%} hit target {self.strategy_config.leg_profit_target_pct:.0%}",
                        metadata={'exit_type': 'leg_profit_booking', 'leg': 'call', 'profit_pct': call_profit_pct}
                    )
                    signals.append(call_exit)
                    
                    # Update position to remove call leg and store P&L
                    position.call_pnl = call_pnl  # Store the P&L for this leg
                    position.call_quantity = 0
                    position.call_premium = None
                    position.call_strike = None
                    position.current_call_premium = None
                    
                    self.logger.info(f"Call leg profit booking: {position.symbol} Call@{call_exit.strike}, "
                                   f"Profit: ₹{call_pnl:,.0f} ({call_profit_pct:.0%})")

                    # 🎯 IMMEDIATE HEDGE REBALANCING: Trigger when individual legs exit
                    if (self.hedge_position and
                        self.strategy_config.enable_leg_exit_hedge_rebalancing):
                        self.logger.info(f"🔄 IMMEDIATE HEDGE REBALANCING triggered by {position.symbol} CALL leg exit")
                        hedge_rebalance_signals = self._create_immediate_leg_hedge_rebalance_signals(
                            current_date, position, "call", call_pnl
                        )
                        signals.extend(hedge_rebalance_signals)
            
            # Check PUT leg profit
            if position.put_quantity != 0 and position.put_strike and position.put_premium:
                put_pnl, put_profit_pct = self._calculate_leg_pnl(position, "put", current_date)
                
                if put_profit_pct >= self.strategy_config.leg_profit_target_pct:
                    # Generate buy signal to close only put leg
                    put_exit = TradingSignal(
                        symbol=position.symbol,
                        strike=position.put_strike,
                        expiry=position.expiry,
                        option_type=OptionType.PUT,
                        action=SignalAction.BUY,
                        quantity=abs(position.put_quantity),
                        reason=f"Put leg profit {put_profit_pct:.0%} hit target {self.strategy_config.leg_profit_target_pct:.0%}",
                        metadata={'exit_type': 'leg_profit_booking', 'leg': 'put', 'profit_pct': put_profit_pct}
                    )
                    signals.append(put_exit)
                    
                    # Update position to remove put leg and store P&L
                    position.put_pnl = put_pnl  # Store the P&L for this leg
                    position.put_quantity = 0
                    position.put_premium = None
                    position.put_strike = None
                    position.current_put_premium = None
                    
                    self.logger.info(f"Put leg profit booking: {position.symbol} Put@{put_exit.strike}, "
                                   f"Profit: ₹{put_pnl:,.0f} ({put_profit_pct:.0%})")

                    # 🎯 IMMEDIATE HEDGE REBALANCING: Trigger when individual legs exit
                    if (self.hedge_position and
                        self.strategy_config.enable_leg_exit_hedge_rebalancing):
                        self.logger.info(f"🔄 IMMEDIATE HEDGE REBALANCING triggered by {position.symbol} PUT leg exit")
                        hedge_rebalance_signals = self._create_immediate_leg_hedge_rebalance_signals(
                            current_date, position, "put", put_pnl
                        )
                        signals.extend(hedge_rebalance_signals)
            
            # If both legs are closed, remove position from tracking
            if position.call_quantity == 0 and position.put_quantity == 0:
                if position.symbol in self.positions:
                    # Calculate final P&L by summing stored leg P&L
                    final_pnl = position.call_pnl + position.put_pnl
                    position.final_pnl = final_pnl
                    position.realized_pnl = final_pnl
                    
                    # Add to completed positions and log summary
                    self.completed_positions.append(position)
                    self._log_position_summary(position, current_date)
                    
                    del self.positions[position.symbol]
        
        except Exception as e:
            self.logger.error(f"Error checking leg profit targets for {position.symbol}: {e}")
        
        return signals
    
    def _check_leg_stop_losses(self, position: PositionState, current_date: date) -> List[TradingSignal]:
        """Check if individual legs have hit stop loss targets."""
        signals = []
        
        if not self.strategy_config.enable_leg_stop_loss:
            return signals
        
        try:
            # Check CALL leg stop loss
            if position.call_quantity != 0 and position.call_strike and position.call_premium:
                call_pnl, call_loss_pct = self._calculate_leg_loss_pct(position, "call", current_date)
                
                if call_loss_pct >= self.strategy_config.leg_stop_loss_pct:
                    # Generate buy signal to close only call leg
                    call_exit = TradingSignal(
                        symbol=position.symbol,
                        strike=position.call_strike,
                        expiry=position.expiry,
                        option_type=OptionType.CALL,
                        action=SignalAction.BUY,
                        quantity=abs(position.call_quantity),
                        reason=f"Call leg stop loss {call_loss_pct:.0%} hit limit {self.strategy_config.leg_stop_loss_pct:.0%}",
                        metadata={'exit_type': 'leg_stop_loss', 'leg': 'call', 'loss_pct': call_loss_pct}
                    )
                    signals.append(call_exit)
                    
                    # Update position to remove call leg and store P&L
                    position.call_pnl = call_pnl  # Store the P&L for this leg
                    position.call_quantity = 0
                    position.call_premium = None
                    position.call_strike = None
                    position.current_call_premium = None
                    
                    self.logger.warning(f"Call leg stop loss: {position.symbol} Call@{call_exit.strike}, "
                                       f"Loss: ₹{call_pnl:,.0f} ({call_loss_pct:.0%})")

                    # 🎯 IMMEDIATE HEDGE REBALANCING: Trigger when individual legs exit due to stop loss
                    if (self.hedge_position and
                        self.strategy_config.enable_leg_exit_hedge_rebalancing):
                        self.logger.info(f"🔄 IMMEDIATE HEDGE REBALANCING triggered by {position.symbol} CALL leg stop loss")
                        hedge_rebalance_signals = self._create_immediate_leg_hedge_rebalance_signals(
                            current_date, position, "call", call_pnl
                        )
                        signals.extend(hedge_rebalance_signals)
            
            # Check PUT leg stop loss
            if position.put_quantity != 0 and position.put_strike and position.put_premium:
                put_pnl, put_loss_pct = self._calculate_leg_loss_pct(position, "put", current_date)
                
                if put_loss_pct >= self.strategy_config.leg_stop_loss_pct:
                    # Generate buy signal to close only put leg
                    put_exit = TradingSignal(
                        symbol=position.symbol,
                        strike=position.put_strike,
                        expiry=position.expiry,
                        option_type=OptionType.PUT,
                        action=SignalAction.BUY,
                        quantity=abs(position.put_quantity),
                        reason=f"Put leg stop loss {put_loss_pct:.0%} hit limit {self.strategy_config.leg_stop_loss_pct:.0%}",
                        metadata={'exit_type': 'leg_stop_loss', 'leg': 'put', 'loss_pct': put_loss_pct}
                    )
                    signals.append(put_exit)
                    
                    # Update position to remove put leg and store P&L
                    position.put_pnl = put_pnl  # Store the P&L for this leg
                    position.put_quantity = 0
                    position.put_premium = None
                    position.put_strike = None
                    position.current_put_premium = None
                    
                    self.logger.warning(f"Put leg stop loss: {position.symbol} Put@{put_exit.strike}, "
                                       f"Loss: ₹{put_pnl:,.0f} ({put_loss_pct:.0%})")

                    # 🎯 IMMEDIATE HEDGE REBALANCING: Trigger when individual legs exit due to stop loss
                    if (self.hedge_position and
                        self.strategy_config.enable_leg_exit_hedge_rebalancing):
                        self.logger.info(f"🔄 IMMEDIATE HEDGE REBALANCING triggered by {position.symbol} PUT leg stop loss")
                        hedge_rebalance_signals = self._create_immediate_leg_hedge_rebalance_signals(
                            current_date, position, "put", put_pnl
                        )
                        signals.extend(hedge_rebalance_signals)
            
            # If both legs are closed, remove position from tracking
            if position.call_quantity == 0 and position.put_quantity == 0:
                if position.symbol in self.positions:
                    # Calculate final P&L by summing stored leg P&L
                    final_pnl = position.call_pnl + position.put_pnl
                    position.final_pnl = final_pnl
                    position.realized_pnl = final_pnl
                    
                    # Add to completed positions and log summary
                    self.completed_positions.append(position)
                    self._log_position_summary(position, current_date)
                    
                    del self.positions[position.symbol]
        
        except Exception as e:
            self.logger.error(f"Error checking leg stop losses for {position.symbol}: {e}")
        
        return signals
    
    def _calculate_leg_loss_pct(self, position: PositionState, leg: str, current_date: date) -> Tuple[float, float]:
        """Calculate P&L and loss percentage for a specific leg.
        
        Returns:
            Tuple[float, float]: (pnl_amount, loss_percentage_of_premium)
        """
        
        if leg == "call" and position.call_quantity != 0 and position.call_strike:
            current_price = self.data_manager.get_option_price(
                position.symbol, position.call_strike, position.expiry, "call", current_date
            )
            if current_price and position.call_premium:
                # For short positions, loss when current price > entry price
                pnl_per_unit = position.call_premium - current_price
                pnl = pnl_per_unit * abs(position.call_quantity)
                pnl *= position.lot_size
                
                # Calculate loss percentage relative to premium paid
                if pnl < 0:  # Only calculate loss percentage for actual losses
                    loss_pct = abs(pnl_per_unit) / position.call_premium
                else:
                    loss_pct = 0.0  # No loss
                
                return pnl, loss_pct
        
        elif leg == "put" and position.put_quantity != 0 and position.put_strike:
            current_price = self.data_manager.get_option_price(
                position.symbol, position.put_strike, position.expiry, "put", current_date
            )
            if current_price and position.put_premium:
                # For short positions, loss when current price > entry price
                pnl_per_unit = position.put_premium - current_price
                pnl = pnl_per_unit * abs(position.put_quantity)
                pnl *= position.lot_size
                
                # Calculate loss percentage relative to premium paid
                if pnl < 0:  # Only calculate loss percentage for actual losses
                    loss_pct = abs(pnl_per_unit) / position.put_premium
                else:
                    loss_pct = 0.0  # No loss
                
                return pnl, loss_pct
        
        return 0.0, 0.0
    
    def _check_breakout_adjustments(self, position: PositionState, current_date: date) -> List[TradingSignal]:
        """Check for breakouts and generate adjustment signals or exit signals if max adjustments reached."""
        signals = []
        
        try:
            # Get current spot price
            spot_price = self.data_manager.get_stock_price(position.symbol, current_date)
            if not spot_price:
                return signals
            
            # Detect breakout
            breakout_direction = self._detect_breakout(position, spot_price)
            
            if breakout_direction != BreakoutDirection.NONE:
                # If we've hit max adjustments, exit the position immediately on breakout
                if position.adjustment_count >= self.strategy_config.max_adjustments_per_stock:
                    exit_signals = self._generate_exit_signals(
                        position, 
                        current_date, 
                        f"Breakout after max adjustments ({position.adjustment_count}/{self.strategy_config.max_adjustments_per_stock}) - {breakout_direction.value} move detected"
                    )
                    signals.extend(exit_signals)
                    
                    # Log the critical exit decision
                    self.logger.warning(f"🚨 MAX ADJUSTMENTS EXIT: {position.symbol} | Breakout: {breakout_direction.value} | Spot: ₹{spot_price:.2f}")
                    self.logger.warning(f"  ├─ Adjustments used: {position.adjustment_count}/{self.strategy_config.max_adjustments_per_stock}")
                    self.logger.warning(f"  ├─ Position type: {position.position_type.value}")
                    if position.call_strike:
                        self.logger.warning(f"  ├─ Call strike: {position.call_strike}")
                    if position.put_strike:
                        self.logger.warning(f"  ├─ Put strike: {position.put_strike}")
                    self.logger.warning(f"  └─ Exiting to prevent further losses")
                    
                    return signals
                
                # Check minimum days between adjustments
                if (position.last_adjustment_date and 
                    (current_date - position.last_adjustment_date).days < self.strategy_config.min_days_between_adjustments):
                    return signals
                
                # Generate normal adjustment signals if adjustments are still allowed
                adjustment_signals = self._generate_adjustment_signals(position, breakout_direction, current_date)
                signals.extend(adjustment_signals)
            
        except Exception as e:
            self.logger.error(f"Error checking breakout adjustments: {e}")
        
        return signals
    
    def _detect_breakout(self, position: PositionState, spot_price: float) -> BreakoutDirection:
        """Detect if spot price has broken out based on current position type with configurable buffer."""
        
        buffer = self.strategy_config.adjustment_trigger_buffer_pct
        
        # For strangle positions, check against actual option strikes with buffer
        if position.position_type == PositionType.STRANGLE:
            # Check if we have active call position
            if position.call_strike and position.call_quantity != 0:
                # Upside breakout: spot price crosses call strike (with buffer for cushion)
                # If buffer=0.01 (1%), trigger when spot > call_strike * (1 + 0.01) = call_strike * 1.01
                upside_trigger = position.call_strike * (1 + buffer)
                if spot_price > upside_trigger:
                    return BreakoutDirection.UPSIDE
            
            # Check if we have active put position
            if position.put_strike and position.put_quantity != 0:
                # Downside breakout: spot price crosses put strike (with buffer for cushion)  
                # If buffer=0.01 (1%), trigger when spot < put_strike * (1 - 0.01) = put_strike * 0.99
                downside_trigger = position.put_strike * (1 - buffer)
                if spot_price < downside_trigger:
                    return BreakoutDirection.DOWNSIDE
                
            return BreakoutDirection.NONE
        
        # For bullish positions (short put only), check downside breakout against put strike
        elif position.position_type == PositionType.BULLISH:
            if position.put_strike:
                # Buffer provides cushion before triggering
                # If buffer=0.01, trigger when spot < put_strike * 0.99
                trigger_level = position.put_strike * (1 - buffer)
                if spot_price < trigger_level:
                    return BreakoutDirection.DOWNSIDE
            return BreakoutDirection.NONE
        
        # For bearish positions (short call only), check upside breakout against call strike
        elif position.position_type == PositionType.BEARISH:
            if position.call_strike:
                # Buffer provides cushion before triggering
                # If buffer=0.01, trigger when spot > call_strike * 1.01
                trigger_level = position.call_strike * (1 + buffer)
                if spot_price > trigger_level:
                    return BreakoutDirection.UPSIDE
            return BreakoutDirection.NONE
        
        return BreakoutDirection.NONE
    
    def _generate_adjustment_signals(self, position: PositionState, breakout_direction: BreakoutDirection, 
                                   current_date: date) -> List[TradingSignal]:
        """Generate adjustment signals based on breakout direction."""
        signals = []
        
        try:
            # Get current market context
            current_spot = self.data_manager.get_stock_price(position.symbol, current_date)
            buffer = self.strategy_config.adjustment_trigger_buffer_pct
            
            # Calculate trigger levels based on actual position strikes (corrected buffer direction)
            if position.position_type == PositionType.STRANGLE:
                if breakout_direction == BreakoutDirection.UPSIDE and position.call_strike:
                    trigger_level = position.call_strike * (1 + buffer)
                elif breakout_direction == BreakoutDirection.DOWNSIDE and position.put_strike:
                    trigger_level = position.put_strike * (1 - buffer)
                else:
                    trigger_level = current_spot  # Fallback
            elif position.position_type == PositionType.BULLISH:
                trigger_level = position.put_strike * (1 - buffer)
            else:  # BEARISH
                trigger_level = position.call_strike * (1 + buffer)
            
            # Log pre-adjustment state
            current_pnl = self._calculate_position_pnl(position, current_date)
            self.logger.info(f"🔄 ADJUSTMENT #{position.adjustment_count + 1}: {position.symbol} | Date: {current_date} | Breakout: {breakout_direction.value}")
            self.logger.info(f"  ├─ Spot: ₹{current_spot:.2f} | Trigger: ₹{trigger_level:.2f} | Buffer: {buffer:.1%}")
            self.logger.info(f"  ├─ Current Position: {position.position_type.value} | P&L: ₹{current_pnl:,.0f}")
            
            # Log what's being closed
            if position.call_quantity != 0 and position.put_quantity != 0:
                self.logger.info(f"  ├─ Closing: Call@{position.call_strike} & Put@{position.put_strike}")
            elif position.call_quantity != 0:
                self.logger.info(f"  ├─ Closing: Call@{position.call_strike}")
            elif position.put_quantity != 0:
                self.logger.info(f"  ├─ Closing: Put@{position.put_strike}")
            
            # First close existing strangle
            close_signals = self._generate_exit_signals(position, current_date, 
                                                      f"Breakout adjustment: {breakout_direction.value}",
                                                      is_adjustment=True)
            signals.extend(close_signals)
            
            # Then enter directional position
            if breakout_direction == BreakoutDirection.UPSIDE:
                # Enter bullish position (short put only)
                directional_signals = self._generate_bullish_adjustment(position, current_date)
                new_position_type = "Bullish (Put only)"
            else:  # DOWNSIDE
                # Enter bearish position (short call only)
                directional_signals = self._generate_bearish_adjustment(position, current_date)
                new_position_type = "Bearish (Call only)"
            
            signals.extend(directional_signals)
            
            # Update position state
            position.adjustment_count += 1
            position.last_adjustment_date = current_date
            
            # Log post-adjustment state
            self.logger.info(f"  ├─ Opening: {new_position_type}")
            if directional_signals:
                signal = directional_signals[0]
                atm_strike = signal.strike
                self.logger.info(f"  ├─ New Position: {signal.option_type.value}@{atm_strike}")
            
            adjustment_pnl = self._calculate_position_pnl(position, current_date)
            cumulative_pnl = position.cumulative_realized_pnl + adjustment_pnl
            self.logger.info(f"  └─ Adjustment Complete | Current P&L: ₹{adjustment_pnl:,.0f} | Cumulative P&L: ₹{cumulative_pnl:,.0f}")
            
        except Exception as e:
            self.logger.error(f"Error generating adjustment signals: {e}")
        
        return signals
    
    def _generate_bullish_adjustment(self, position: PositionState, current_date: date) -> List[TradingSignal]:
        """Generate signals for bullish adjustment (short put only)."""
        signals = []
        
        try:
            # Get current spot and ATM strike
            spot_price = self.data_manager.get_stock_price(position.symbol, current_date)
            atm_strike = self.data_manager.get_atm_strike(position.symbol, position.expiry, current_date)
            
            if not atm_strike or not spot_price:
                return signals
            
            # Calculate adjustment strike with configurable offset
            # For bullish adjustment (short put), offset below ATM
            offset_pct = self.strategy_config.adjustment_strike_offset_pct
            if offset_pct > 0:
                # Offset below ATM: ATM * (1 - offset_pct)
                target_strike_level = atm_strike * (1 - offset_pct)
                adjustment_strike = self.data_manager.find_closest_strike(
                    position.symbol, target_strike_level, position.expiry, current_date
                )
                if not adjustment_strike:
                    self.logger.warning(f"Could not find offset strike, using ATM: {atm_strike}")
                    adjustment_strike = atm_strike
            else:
                adjustment_strike = atm_strike
            
            # Get put price for the adjustment strike
            put_price = self.data_manager.get_option_price(position.symbol, adjustment_strike, position.expiry, "put", current_date)
            if not put_price:
                put_price = max(10, (adjustment_strike - spot_price) * 0.1)  # Estimate
            
            # Calculate quantity - use whichever leg was active
            if position.position_type == PositionType.BEARISH:
                quantity = abs(position.call_quantity)
            elif position.position_type == PositionType.STRANGLE:
                # For strangle, use the non-zero quantity (either call or put)
                if position.call_quantity != 0:
                    quantity = abs(position.call_quantity)
                elif position.put_quantity != 0:
                    quantity = abs(position.put_quantity)
                else:
                    # Both legs closed/empty - shouldn't happen
                    self.logger.warning(f"Bullish adjustment skipped: no active legs for {position.symbol}")
                    return signals
            else:
                # For existing BULLISH position
                quantity = abs(position.put_quantity)
            
            # Update position state for bullish adjustment
            position.position_type = PositionType.BULLISH
            position.put_strike = adjustment_strike
            position.put_premium = put_price
            position.call_strike = None
            position.call_premium = None
            position.call_quantity = 0
            position.put_quantity = -quantity
            
            # Calculate proper margin and store premium collected  
            exposure = position.lot_size * quantity * spot_price
            position.margin_deployed = exposure * self.strategy_config.margin_percentage
            position.exposure = exposure  # Update exposure for new position
            position.metadata['premium_collected'] = put_price * position.lot_size * quantity
            
            # Update current market prices
            position.current_spot_price = spot_price
            position.current_put_premium = put_price
            position.current_call_premium = None
            
            # Generate sell signal for adjustment put
            strike_description = f"ATM" if offset_pct == 0 else f"{offset_pct:.1%} OTM"
            put_signal = TradingSignal(
                symbol=position.symbol,
                strike=adjustment_strike,
                expiry=position.expiry,
                option_type=OptionType.PUT,
                action=SignalAction.SELL,
                quantity=quantity,
                reason=f"Bullish adjustment: Sell {strike_description} put@{adjustment_strike} at ₹{spot_price}",
                metadata={'position_type': 'bullish_adjustment', 'adjustment_count': position.adjustment_count, 'strike_offset_pct': offset_pct}
            )
            
            signals.append(put_signal)
            
        except Exception as e:
            self.logger.error(f"Error generating bullish adjustment: {e}")
        
        return signals
    
    def _generate_bearish_adjustment(self, position: PositionState, current_date: date) -> List[TradingSignal]:
        """Generate signals for bearish adjustment (short call only)."""
        signals = []
        
        try:
            # Get current spot and ATM strike
            spot_price = self.data_manager.get_stock_price(position.symbol, current_date)
            atm_strike = self.data_manager.get_atm_strike(position.symbol, position.expiry, current_date)
            
            if not atm_strike or not spot_price:
                return signals
            
            # Calculate adjustment strike with configurable offset
            # For bearish adjustment (short call), offset above ATM
            offset_pct = self.strategy_config.adjustment_strike_offset_pct
            if offset_pct > 0:
                # Offset above ATM: ATM * (1 + offset_pct)
                target_strike_level = atm_strike * (1 + offset_pct)
                adjustment_strike = self.data_manager.find_closest_strike(
                    position.symbol, target_strike_level, position.expiry, current_date
                )
                if not adjustment_strike:
                    self.logger.warning(f"Could not find offset strike, using ATM: {atm_strike}")
                    adjustment_strike = atm_strike
            else:
                adjustment_strike = atm_strike
            
            # Get call price for the adjustment strike
            call_price = self.data_manager.get_option_price(position.symbol, adjustment_strike, position.expiry, "call", current_date)
            if not call_price:
                call_price = max(10, (spot_price - adjustment_strike) * 0.1)  # Estimate
            
            # Calculate quantity - use whichever leg was active
            if position.position_type == PositionType.BULLISH:
                quantity = abs(position.put_quantity)
            elif position.position_type == PositionType.STRANGLE:
                # For strangle, use the non-zero quantity (either call or put)
                if position.put_quantity != 0:
                    quantity = abs(position.put_quantity)
                elif position.call_quantity != 0:
                    quantity = abs(position.call_quantity)
                else:
                    # Both legs closed/empty - shouldn't happen
                    self.logger.warning(f"Bearish adjustment skipped: no active legs for {position.symbol}")
                    return signals
            else:
                # For existing BEARISH position
                quantity = abs(position.call_quantity)
            
            # Update position state for bearish adjustment
            position.position_type = PositionType.BEARISH
            position.call_strike = adjustment_strike
            position.call_premium = call_price
            position.put_strike = None
            position.put_premium = None
            position.put_quantity = 0
            position.call_quantity = -quantity
            
            # Calculate proper margin and store premium collected
            exposure = position.lot_size * quantity * spot_price
            position.margin_deployed = exposure * self.strategy_config.margin_percentage
            position.exposure = exposure  # Update exposure for new position
            position.metadata['premium_collected'] = call_price * position.lot_size * quantity
            
            # Update current market prices
            position.current_spot_price = spot_price
            position.current_call_premium = call_price
            position.current_put_premium = None
            
            # Generate sell signal for adjustment call
            strike_description = f"ATM" if offset_pct == 0 else f"{offset_pct:.1%} OTM"
            call_signal = TradingSignal(
                symbol=position.symbol,
                strike=adjustment_strike,
                expiry=position.expiry,
                option_type=OptionType.CALL,
                action=SignalAction.SELL,
                quantity=quantity,
                reason=f"Bearish adjustment: Sell {strike_description} call@{adjustment_strike} at ₹{spot_price}",
                metadata={'position_type': 'bearish_adjustment', 'adjustment_count': position.adjustment_count, 'strike_offset_pct': offset_pct}
            )
            
            signals.append(call_signal)
            
        except Exception as e:
            self.logger.error(f"Error generating bearish adjustment: {e}")
        
        return signals
    
    def _generate_exit_signals(self, position: PositionState, current_date: date, reason: str, is_adjustment: bool = False) -> List[TradingSignal]:
        """Generate exit signals for a position."""
        signals = []
        
        try:
            # Get current option prices for P&L calculation
            call_pnl = 0.0
            put_pnl = 0.0
            current_call_price = None
            current_put_price = None
            
            # Close call leg if it exists
            if position.call_quantity != 0:
                current_call_price = self.data_manager.get_option_price(
                    position.symbol, position.call_strike, position.expiry, "call", current_date
                )
                if current_call_price and position.call_premium:
                    call_pnl_per_unit = position.call_premium - current_call_price
                    call_pnl = call_pnl_per_unit * abs(position.call_quantity) * position.lot_size
                
                call_signal = TradingSignal(
                    symbol=position.symbol,
                    strike=position.call_strike,
                    expiry=position.expiry,
                    option_type=OptionType.CALL,
                    action=SignalAction.BUY,  # Buy to close short position
                    quantity=abs(position.call_quantity),
                    reason=reason,
                    metadata={'position_type': 'exit', 'leg': 'call'}
                )
                signals.append(call_signal)
            
            # Close put leg if it exists
            if position.put_quantity != 0:
                current_put_price = self.data_manager.get_option_price(
                    position.symbol, position.put_strike, position.expiry, "put", current_date
                )
                if current_put_price and position.put_premium:
                    put_pnl_per_unit = position.put_premium - current_put_price
                    put_pnl = put_pnl_per_unit * abs(position.put_quantity) * position.lot_size
                
                put_signal = TradingSignal(
                    symbol=position.symbol,
                    strike=position.put_strike,
                    expiry=position.expiry,
                    option_type=OptionType.PUT,
                    action=SignalAction.BUY,  # Buy to close short position
                    quantity=abs(position.put_quantity),
                    reason=reason,
                    metadata={'position_type': 'exit', 'leg': 'put'}
                )
                signals.append(put_signal)
            
            # Calculate final P&L and update position
            final_pnl = self._calculate_position_pnl(position, current_date)
            position.realized_pnl = final_pnl
            position.unrealized_pnl = 0.0
            
            # For adjustments, accumulate P&L instead of resetting
            if is_adjustment:
                position.cumulative_realized_pnl += final_pnl
            else:
                # For final exits, use total cumulative P&L
                position.cumulative_realized_pnl += final_pnl
                position.final_pnl = position.cumulative_realized_pnl
            
            # Store leg P&L for detailed tracking
            if position.call_quantity != 0:
                position.call_pnl = call_pnl
            if position.put_quantity != 0:
                position.put_pnl = put_pnl
            
            # Remove position from tracking only if it's not an adjustment
            if not is_adjustment and position.symbol in self.positions:
                # Add to completed positions for analysis
                self.completed_positions.append(position)
                del self.positions[position.symbol]

                # 🎯 IMMEDIATE HEDGE REBALANCING: Trigger hedge rebalancing when positions exit
                # This ensures hedge adjusts immediately when portfolio composition changes
                if (self.hedge_position and
                    self.strategy_config.enable_immediate_hedge_rebalancing):
                    self.logger.info(f"🔄 IMMEDIATE HEDGE REBALANCING triggered by {position.symbol} exit")
                    hedge_rebalance_signals = self._create_immediate_hedge_rebalance_signals(current_date, position)
                    signals.extend(hedge_rebalance_signals)

                # Log comprehensive position summary
                self._log_position_summary(position, current_date)
            
            # Update trade statistics
            self.total_trades += 1
            if final_pnl > 0:
                self.winning_trades += 1
            
            # Enhanced exit logging with P&L breakdown
            current_spot = self.data_manager.get_stock_price(position.symbol, current_date)
            self.logger.info(f"📉 EXIT: {position.symbol} {position.position_type.value} | Reason: {reason} | Spot: ₹{current_spot:.2f}")
            
            if position.call_quantity != 0 and current_call_price:
                self.logger.info(f"  ├─ BUY Call@{position.call_strike} x{abs(position.call_quantity)} | "
                               f"Entry: ₹{position.call_premium:.2f} → Exit: ₹{current_call_price:.2f} | Leg P&L: ₹{call_pnl:,.0f}")
            
            if position.put_quantity != 0 and current_put_price:
                self.logger.info(f"  ├─ BUY Put@{position.put_strike} x{abs(position.put_quantity)} | "
                               f"Entry: ₹{position.put_premium:.2f} → Exit: ₹{current_put_price:.2f} | Leg P&L: ₹{put_pnl:,.0f}")
            
            days_held = (current_date - position.entry_date).days
            self.logger.info(f"  └─ Position P&L: ₹{final_pnl:,.0f} | Days Held: {days_held} | Win: {'✅' if final_pnl > 0 else '❌'}")
            
        except Exception as e:
            self.logger.error(f"Error generating exit signals: {e}")
        
        return signals

    def _create_immediate_hedge_rebalance_signals(self, current_date: date, exited_position: PositionState) -> List[TradingSignal]:
        """
        Create immediate hedge rebalance signals when a position exits.

        This method analyzes the exited position to determine what exposure was lost
        and immediately adjusts corresponding hedge legs without waiting for the normal
        rebalancing window.

        Args:
            current_date: Date of the exit
            exited_position: The position that just exited

        Returns:
            List[TradingSignal]: Hedge adjustment signals
        """
        signals = []

        try:
            if not self.hedge_position:
                return signals

            # Analyze what exposure was lost
            lost_call_exposure = 0.0
            lost_put_exposure = 0.0

            if exited_position.position_type == PositionType.STRANGLE:
                # Lost both CALL and PUT exposure
                if exited_position.call_quantity != 0:
                    lost_call_exposure = exited_position.exposure / 2
                if exited_position.put_quantity != 0:
                    lost_put_exposure = exited_position.exposure / 2

            elif exited_position.position_type == PositionType.BULLISH:
                # Lost PUT exposure (short put position exited)
                lost_put_exposure = exited_position.exposure

            elif exited_position.position_type == PositionType.BEARISH:
                # Lost CALL exposure (short call position exited)
                lost_call_exposure = exited_position.exposure

            self.logger.info(f"  ├─ Lost CALL Exposure: ₹{lost_call_exposure:,.0f}")
            self.logger.info(f"  ├─ Lost PUT Exposure: ₹{lost_put_exposure:,.0f}")

            # Calculate current and required hedge lots after the exit
            current_call_lots = self.hedge_position.call_quantity if self.hedge_position.call_quantity > 0 else 0
            current_put_lots = self.hedge_position.put_quantity if self.hedge_position.put_quantity > 0 else 0

            # Calculate new required lots based on remaining portfolio
            required_call_lots, required_put_lots = self._calculate_required_hedge_lots_directional(current_date)

            self.logger.info(f"  ├─ Current Hedge - CALL: {current_call_lots}, PUT: {current_put_lots}")
            self.logger.info(f"  ├─ Required Hedge - CALL: {required_call_lots}, PUT: {required_put_lots}")

            # Only trigger if there's a meaningful difference (avoid micro-adjustments)
            call_difference = required_call_lots - current_call_lots
            put_difference = required_put_lots - current_put_lots

            immediate_rebalance_threshold = self.strategy_config.immediate_rebalance_threshold_lots

            symbol = self.strategy_config.hedge_symbol
            current_spot = self.data_manager.get_stock_price(symbol, current_date)

            if not current_spot:
                self.logger.error(f"Cannot get NIFTY spot price for immediate hedge rebalancing")
                return signals

            # Handle CALL hedge adjustment
            if abs(call_difference) >= immediate_rebalance_threshold:
                call_signals = self._handle_call_hedge_rebalancing(
                    current_date, symbol, self.hedge_position, current_spot,
                    current_call_lots, required_call_lots
                )
                signals.extend(call_signals)

            # Handle PUT hedge adjustment
            if abs(put_difference) >= immediate_rebalance_threshold:
                put_signals = self._handle_put_hedge_rebalancing(
                    current_date, symbol, self.hedge_position, current_spot,
                    current_put_lots, required_put_lots
                )
                signals.extend(put_signals)

            # Update rebalance tracking to prevent conflicting with normal rebalancing
            if signals:
                self.last_hedge_rebalance_date = current_date
                self.hedge_rebalance_history[current_date] = {
                    'trigger': 'immediate_exit',
                    'exited_symbol': exited_position.symbol,
                    'exited_position_type': exited_position.position_type.value,
                    'lost_call_exposure': lost_call_exposure,
                    'lost_put_exposure': lost_put_exposure,
                    'call_adjustment': call_difference,
                    'put_adjustment': put_difference,
                    'signals_generated': len(signals),
                    'remaining_positions': len(self.positions)
                }

                self.logger.info(f"  └─ Immediate Hedge Rebalancing: {len(signals)} signals generated")
            else:
                self.logger.info(f"  └─ No immediate hedge adjustment needed (differences below threshold)")

        except Exception as e:
            self.logger.error(f"Error creating immediate hedge rebalance signals: {e}")

        return signals

    def _create_immediate_leg_hedge_rebalance_signals(self, current_date: date, position: PositionState,
                                                    closed_leg: str, leg_pnl: float) -> List[TradingSignal]:
        """
        Create immediate hedge rebalance signals when an individual leg exits.

        This method handles partial hedge adjustments when only one leg of a position
        closes (due to profit booking or stop loss) while the other leg remains active.

        Args:
            current_date: Date of the leg exit
            position: The position that had a leg close
            closed_leg: Which leg closed ("call" or "put")
            leg_pnl: P&L of the closed leg

        Returns:
            List[TradingSignal]: Hedge adjustment signals
        """
        signals = []

        try:
            if not self.hedge_position:
                return signals

            # Calculate exposure change from the closed leg
            lost_call_exposure = 0.0
            lost_put_exposure = 0.0

            if closed_leg == "call":
                if position.position_type == PositionType.STRANGLE:
                    # Lost half the exposure (CALL side of strangle)
                    lost_call_exposure = position.exposure / 2
                elif position.position_type == PositionType.BEARISH:
                    # Lost all CALL exposure (entire bearish position was CALL-only)
                    lost_call_exposure = position.exposure
                    # Position becomes inactive after CALL leg closes
                    position.position_type = PositionType.STRANGLE  # Reset for consistency

            elif closed_leg == "put":
                if position.position_type == PositionType.STRANGLE:
                    # Lost half the exposure (PUT side of strangle)
                    lost_put_exposure = position.exposure / 2
                elif position.position_type == PositionType.BULLISH:
                    # Lost all PUT exposure (entire bullish position was PUT-only)
                    lost_put_exposure = position.exposure
                    # Position becomes inactive after PUT leg closes
                    position.position_type = PositionType.STRANGLE  # Reset for consistency

            self.logger.info(f"  ├─ {closed_leg.upper()} Leg Closed: Loss ₹{lost_call_exposure + lost_put_exposure:,.0f} exposure")
            self.logger.info(f"  ├─ Lost CALL Exposure: ₹{lost_call_exposure:,.0f}")
            self.logger.info(f"  ├─ Lost PUT Exposure: ₹{lost_put_exposure:,.0f}")

            # Calculate current and required hedge lots after the leg exit
            current_call_lots = self.hedge_position.call_quantity if self.hedge_position.call_quantity > 0 else 0
            current_put_lots = self.hedge_position.put_quantity if self.hedge_position.put_quantity > 0 else 0

            # Calculate new required lots based on remaining portfolio
            required_call_lots, required_put_lots = self._calculate_required_hedge_lots_directional(current_date)

            self.logger.info(f"  ├─ Current Hedge - CALL: {current_call_lots}, PUT: {current_put_lots}")
            self.logger.info(f"  ├─ Required Hedge - CALL: {required_call_lots}, PUT: {required_put_lots}")

            # Only trigger if there's a meaningful difference
            call_difference = required_call_lots - current_call_lots
            put_difference = required_put_lots - current_put_lots

            immediate_rebalance_threshold = self.strategy_config.immediate_rebalance_threshold_lots

            symbol = self.strategy_config.hedge_symbol
            current_spot = self.data_manager.get_stock_price(symbol, current_date)

            if not current_spot:
                self.logger.error(f"Cannot get NIFTY spot price for immediate leg hedge rebalancing")
                return signals

            # Focus on the relevant hedge leg that corresponds to the closed position leg
            if closed_leg == "call" and abs(call_difference) >= immediate_rebalance_threshold:
                # CALL leg closed, adjust CALL hedge
                call_signals = self._handle_call_hedge_rebalancing(
                    current_date, symbol, self.hedge_position, current_spot,
                    current_call_lots, required_call_lots
                )
                signals.extend(call_signals)

            elif closed_leg == "put" and abs(put_difference) >= immediate_rebalance_threshold:
                # PUT leg closed, adjust PUT hedge
                put_signals = self._handle_put_hedge_rebalancing(
                    current_date, symbol, self.hedge_position, current_spot,
                    current_put_lots, required_put_lots
                )
                signals.extend(put_signals)

            # Update rebalance tracking
            if signals:
                self.last_hedge_rebalance_date = current_date
                self.hedge_rebalance_history[current_date] = {
                    'trigger': 'immediate_leg_exit',
                    'position_symbol': position.symbol,
                    'closed_leg': closed_leg,
                    'leg_pnl': leg_pnl,
                    'lost_call_exposure': lost_call_exposure,
                    'lost_put_exposure': lost_put_exposure,
                    'call_adjustment': call_difference if closed_leg == "call" else 0,
                    'put_adjustment': put_difference if closed_leg == "put" else 0,
                    'signals_generated': len(signals),
                    'remaining_positions': len(self.positions),
                    'position_still_active': position.call_quantity != 0 or position.put_quantity != 0
                }

                self.logger.info(f"  └─ Immediate {closed_leg.upper()} Hedge Adjustment: {len(signals)} signals generated")
            else:
                self.logger.info(f"  └─ No immediate {closed_leg.upper()} hedge adjustment needed (difference below threshold)")

        except Exception as e:
            self.logger.error(f"Error creating immediate leg hedge rebalance signals: {e}")

        return signals

    def _generate_hedge_signals(self, current_date: date) -> List[TradingSignal]:
        """
        Generate hedge signals for NIFTY positions with dynamic rebalancing.

        Strategy: Monthly long strangle on NIFTY (4% OTM call and put)
        - Entry: First 3 trading days of each month with conservative sizing
        - Rebalancing: Days 2-3 to adjust hedge based on actual portfolio exposure
        - Exit: T-1 before monthly expiry or at 80% loss
        """
        signals = []

        try:
            # Check if hedge is enabled
            if not hasattr(self.strategy_config, 'hedge_symbol') or not self.strategy_config.hedge_symbol:
                return signals

            # Entry logic: Enter hedge if no current hedge position and we're in first 3 trading days
            if not self.hedge_position:
                if self._should_enter_hedge_position(current_date):
                    hedge_entry_signals = self._create_hedge_entry_signals(current_date)
                    signals.extend(hedge_entry_signals)
                    self.logger.info(f"🛡️  Hedge Entry: NIFTY long strangle on {current_date}")

            # Rebalancing logic: Adjust hedge quantity based on actual portfolio exposure
            elif self._should_rebalance_hedge_position(current_date):
                # Enhanced rebalancing logging
                current_hedge_lots = self._get_current_hedge_lots()
                required_hedge_lots = self._calculate_required_hedge_lots(current_date)
                active_positions = len(self.positions)
                total_portfolio_exposure = sum(p.exposure for p in self.positions.values())

                self.logger.info(f"🔄 HEDGE REBALANCING TRIGGERED - {current_date}")
                self.logger.info(f"  ├─ Portfolio Status: {active_positions} active positions, ₹{total_portfolio_exposure:,.0f} total exposure")
                self.logger.info(f"  ├─ Current Hedge: {current_hedge_lots} lots")
                self.logger.info(f"  ├─ Required Hedge: {required_hedge_lots} lots")
                self.logger.info(f"  └─ Adjustment: {required_hedge_lots - current_hedge_lots:+d} lots needed")

                hedge_rebalance_signals = self._create_hedge_rebalance_signals(current_date)
                signals.extend(hedge_rebalance_signals)

                if hedge_rebalance_signals:
                    self.logger.info(f"🛡️  Hedge Rebalancing Complete: {len(hedge_rebalance_signals)} signals generated")

            # Exit logic: Check if we should exit existing hedge position
            elif self._should_exit_hedge_position(current_date):
                hedge_exit_signals = self._create_hedge_exit_signals(current_date)
                signals.extend(hedge_exit_signals)
                self.logger.info(f"🛡️  Hedge Exit: Closing NIFTY hedge on {current_date}")

        except Exception as e:
            self.logger.error(f"Error generating hedge signals: {e}")

        return signals
    
    def _should_enter_hedge_position(self, current_date: date) -> bool:
        """Check if we should enter a new hedge position."""
        try:
            # Only enter on first few trading days of the month
            month_start = date(current_date.year, current_date.month, 1)
            trading_dates = self.data_manager.get_trading_dates(month_start, current_date)
            
            # Enter hedge only in first 3 trading days of month
            if len(trading_dates) > 3:
                return False
                
            # Ensure we have NIFTY data
            spot_price = self.data_manager.get_stock_price(self.strategy_config.hedge_symbol, current_date)
            if not spot_price:
                self.logger.warning(f"No NIFTY spot price available for {current_date}")
                return False
                
            return True
            
        except Exception as e:
            self.logger.error(f"Error checking hedge entry condition: {e}")
            return False
            
    def _should_exit_hedge_position(self, current_date: date) -> bool:
        """Check if we should exit existing hedge position."""
        try:
            if not self.hedge_position:
                return False
                
            # Exit T-1 before expiry
            expiry_date = self.hedge_position.expiry
            days_to_expiry = (expiry_date - current_date).days
            
            if days_to_expiry <= self.strategy_config.exit_days_before_expiry:
                self.logger.info(f"Hedge exit: {days_to_expiry} days to expiry")
                return True
                
            # Exit if hedge loss exceeds 80% (hedge should be protection, not drag)
            hedge_pnl = self._calculate_position_pnl(self.hedge_position, current_date)
            initial_premium = 0
            if self.hedge_position.call_premium:
                initial_premium += self.hedge_position.call_premium * abs(self.hedge_position.call_quantity)
            if self.hedge_position.put_premium:
                initial_premium += self.hedge_position.put_premium * abs(self.hedge_position.put_quantity)
            initial_premium *= self.hedge_position.lot_size
            
            if initial_premium > 0 and hedge_pnl < -0.8 * initial_premium:
                self.logger.info(f"Hedge exit: 80% loss threshold reached (P&L: ₹{hedge_pnl:,.0f})")
                return True
                
            return False
            
        except Exception as e:
            self.logger.error(f"Error checking hedge exit condition: {e}")
            return False

    def _calculate_dynamic_market_based_portfolio_exposure(self, current_date: date) -> float:
        """
        Calculate expected portfolio exposure based on ACTUAL MARKET PRICES and lot sizes.

        CRITICAL: This must NEVER use fixed capital amounts (like ₹200,000 per stock).
        Instead, it calculates: SUM(stock_price × lot_size × lots_per_position) for all stocks.

        This ensures hedge sizing reflects real market exposure, not artificial capital allocation.

        Args:
            current_date: Date for which to calculate exposure

        Returns:
            float: Expected total portfolio exposure based on current market prices
        """
        try:
            total_exposure = 0.0
            exposure_breakdown = []

            # WARNING: NEVER use fixed capital amounts for exposure calculation!
            # Must always use: stock_price * lot_size * quantity

            for stock_symbol in self.strategy_config.stock_list:
                stock_spot_price = self.data_manager.get_stock_price(stock_symbol, current_date)
                stock_lot_size = self.data_manager.get_lot_size(stock_symbol, current_date)

                if stock_spot_price and stock_lot_size:
                    # Exposure per stock = spot_price × lot_size × expected_lots_per_position
                    expected_lots_per_position = self.strategy_config.lots_per_stock_position
                    stock_exposure = stock_spot_price * stock_lot_size * expected_lots_per_position
                    total_exposure += stock_exposure

                    # Store breakdown for validation logging
                    exposure_breakdown.append({
                        'symbol': stock_symbol,
                        'spot_price': stock_spot_price,
                        'lot_size': stock_lot_size,
                        'lots': expected_lots_per_position,
                        'exposure': stock_exposure
                    })
                else:
                    self.logger.warning(f"Missing price/lot data for {stock_symbol} on {current_date}")

            # Validation logging to ensure market-based calculation
            self.logger.info(f"📊 DYNAMIC MARKET-BASED PORTFOLIO EXPOSURE CALCULATION:")
            self.logger.info(f"  ├─ Date: {current_date}")
            self.logger.info(f"  ├─ Stocks Analyzed: {len(exposure_breakdown)}/{len(self.strategy_config.stock_list)}")

            for i, breakdown in enumerate(exposure_breakdown[:5], 1):  # Show first 5 for brevity
                self.logger.info(f"  ├─ {breakdown['symbol']}: ₹{breakdown['spot_price']:.2f} × {breakdown['lot_size']} × {breakdown['lots']} = ₹{breakdown['exposure']:,.0f}")

            if len(exposure_breakdown) > 5:
                remaining_exposure = sum(b['exposure'] for b in exposure_breakdown[5:])
                self.logger.info(f"  ├─ +{len(exposure_breakdown)-5} more stocks: ₹{remaining_exposure:,.0f}")

            self.logger.info(f"  └─ Total Market-Based Exposure: ₹{total_exposure:,.0f}")

            # Validation: Ensure exposure is reasonable (not suspiciously round numbers)
            if total_exposure > 0:
                # Check if exposure looks like it's based on market prices (should have some decimal variation)
                if total_exposure % 100000 == 0:  # Suspiciously round
                    self.logger.warning(f"⚠️  Exposure suspiciously round: ₹{total_exposure:,.0f} - verify market-based calculation")

            return total_exposure

        except Exception as e:
            self.logger.error(f"Error calculating dynamic market-based portfolio exposure: {e}")
            # Fallback: Try to calculate from current positions if any exist
            if self.positions:
                fallback_exposure = sum(p.exposure for p in self.positions.values())
                self.logger.info(f"Using fallback exposure from current positions: ₹{fallback_exposure:,.0f}")
                return fallback_exposure
            else:
                # Last resort: Use configuration total capital
                fallback = getattr(self.strategy_config, 'total_capital', 5000000)
                self.logger.warning(f"Using last resort fallback exposure: ₹{fallback:,.0f}")
                return fallback

    def _create_hedge_entry_signals(self, current_date: date) -> List[TradingSignal]:
        """Create signals to enter NIFTY hedge position."""
        signals = []
        
        try:
            symbol = self.strategy_config.hedge_symbol
            spot_price = self.data_manager.get_stock_price(symbol, current_date)
            
            if not spot_price:
                self.logger.warning(f"Cannot get spot price for {symbol}")
                return signals
                
            # Get monthly expiry for hedge
            expiry = self.data_manager.get_monthly_expiry(current_date.year, current_date.month)
            if not expiry:
                self.logger.warning(f"Cannot get expiry for {current_date}")
                return signals
                
            # Calculate 4% OTM strikes
            otm_pct = self.strategy_config.hedge_otm_pct
            call_strike = self.data_manager.find_closest_strike(symbol, spot_price * (1 + otm_pct), expiry, current_date)
            put_strike = self.data_manager.find_closest_strike(symbol, spot_price * (1 - otm_pct), expiry, current_date)
            
            if not call_strike or not put_strike:
                self.logger.warning(f"Cannot find hedge strikes for {symbol}")
                return signals
                
            # Get option prices
            call_price = self.data_manager.get_option_price(symbol, call_strike, expiry, "call", current_date)
            put_price = self.data_manager.get_option_price(symbol, put_strike, expiry, "put", current_date)
            
            if not call_price or not put_price:
                self.logger.warning(f"Cannot get hedge option prices for {symbol}")
                return signals
                
            # Calculate dynamic hedge lot sizing based on total portfolio exposure
            lot_size = self.data_manager.get_lot_size(symbol, current_date)

            # 🔍 DETAILED HEDGE CALCULATION DEBUG LOGGING
            self.logger.info(f"🛡️  HEDGE CALCULATION DEBUG - {current_date}")
            self.logger.info(f"  ├─ NIFTY Spot Price: ₹{spot_price:,.2f}")
            self.logger.info(f"  ├─ NIFTY Lot Size: {lot_size}")

            # Calculate total portfolio exposure from all active stock positions
            total_exposure = 0
            active_positions_count = len(self.positions)

            self.logger.info(f"  ├─ Active Stock Positions: {active_positions_count}")

            for i, (pos_symbol, position) in enumerate(self.positions.items(), 1):
                self.logger.info(f"  ├─ Stock {i}/{active_positions_count}: {pos_symbol}")
                self.logger.info(f"  │   ├─ Exposure: ₹{position.exposure:,.0f}")
                self.logger.info(f"  │   ├─ Lot Size: {position.lot_size}")
                self.logger.info(f"  │   ├─ Spot Price: ₹{position.current_spot_price:,.2f}")
                self.logger.info(f"  │   └─ Calculation: {position.lot_size} × 1 × ₹{position.current_spot_price:,.2f} = ₹{position.exposure:,.0f}")
                total_exposure += position.exposure

            self.logger.info(f"  ├─ Total Exposure from Active Positions: ₹{total_exposure:,.0f}")

            # 🛡️ MARKET-BASED HEDGE COVERAGE STRATEGY
            nifty_exposure_per_lot = spot_price * lot_size
            hedge_coverage_ratio = getattr(self.strategy_config, 'hedge_coverage_ratio', 1.0)
            enable_day1_full_coverage = getattr(self.strategy_config, 'hedge_day1_full_coverage', True)

            self.logger.info(f"  ├─ HEDGE CALCULATION BREAKDOWN:")
            self.logger.info(f"  │   ├─ NIFTY Exposure Per Lot: ₹{spot_price:,.2f} × {lot_size} = ₹{nifty_exposure_per_lot:,.0f}")
            self.logger.info(f"  │   ├─ Coverage Ratio: {hedge_coverage_ratio:.0%}")
            self.logger.info(f"  │   └─ Current Active Positions: {len(self.positions)} (for reference)")

            if enable_day1_full_coverage and len(self.positions) == 0:
                # NEW: Full coverage on Day 1 based on expected portfolio exposure using MARKET PRICES
                expected_exposure = self._calculate_dynamic_market_based_portfolio_exposure(current_date)
                calculated_lots = max(1, int((expected_exposure * hedge_coverage_ratio) / nifty_exposure_per_lot))
                lots = calculated_lots  # No artificial cap - size for full expected portfolio

                self.logger.info(f"  ├─ Strategy: Full Day-1 coverage based on market prices + dynamic rebalancing")
                self.logger.info(f"  ├─ Market-Based Portfolio Exposure: ₹{expected_exposure:,.0f} ({len(self.strategy_config.stock_list)} stocks)")
                self.logger.info(f"  ├─ Required Coverage: {expected_exposure / nifty_exposure_per_lot:.1f} lots → {lots} lots")
                self.logger.info(f"  └─ 🎯 FULL DAY-1 MARKET-BASED HEDGE COVERAGE: {lots} lot{'s' if lots != 1 else ''}")

            elif len(self.positions) == 0:
                # Fallback: Conservative sizing if Day-1 full coverage is disabled
                lots = 1
                self.logger.info(f"  ├─ Strategy: Conservative initial sizing (Day-1 full coverage disabled)")
                self.logger.info(f"  ├─ Initial Hedge: 1 lot (no active positions yet)")
                self.logger.info(f"  └─ Rebalancing Plan: Will adjust on Days 2-3 based on actual portfolio exposure")

            else:
                # Dynamic sizing based on actual portfolio exposure (Day 2+)
                calculated_lots = max(1, int((total_exposure * hedge_coverage_ratio) / nifty_exposure_per_lot))
                lots = calculated_lots
                self.logger.info(f"  ├─ Strategy: Dynamic rebalancing based on actual exposure")
                self.logger.info(f"  ├─ Hedge Sizing: {lots} lot(s) ({hedge_coverage_ratio:.0%} coverage)")
                self.logger.info(f"  └─ Based on actual portfolio exposure: ₹{total_exposure:,.0f}")

            self.logger.info(f"  └─ 🎯 FINAL HEDGE SIZING: {lots} lot{'s' if lots != 1 else ''}")

            # Dynamic rebalancing will adjust based on actual portfolio composition
            self.logger.info(f"  ⚡ DYNAMIC REBALANCING: Hedge will auto-adjust on trading days 2-3 based on actual exposure")
            
            # Create hedge position with enhanced cost basis tracking
            self.hedge_position = PositionState(
                symbol=symbol,
                entry_date=current_date,
                expiry=expiry,
                position_type=PositionType.HEDGE,
                call_strike=call_strike,
                put_strike=put_strike,
                call_premium=call_price,
                put_premium=put_price,
                call_quantity=0,  # Will be set by add_call_entry method
                put_quantity=0,   # Will be set by add_put_entry method
                lot_size=lot_size,
                entry_spot_price=spot_price,
                current_spot_price=spot_price
            )

            # Add initial entries using enhanced cost basis tracking
            self.hedge_position.add_call_entry(current_date, call_strike, call_price, lots, lot_size)
            self.hedge_position.add_put_entry(current_date, put_strike, put_price, lots, lot_size)

            # Log cost basis summary
            self.logger.info(f"  ├─ {self.hedge_position.get_call_cost_basis_summary()}")
            self.logger.info(f"  └─ {self.hedge_position.get_put_cost_basis_summary()}")
            
            # Create BUY signals for hedge (long positions)
            call_signal = TradingSignal(
                symbol=symbol,
                strike=call_strike,
                expiry=expiry,
                option_type=OptionType.CALL,
                action=SignalAction.BUY,  # Long hedge
                quantity=lots,
                reason=f"NIFTY hedge entry: Buy {otm_pct:.1%} OTM call@{call_strike} at ₹{spot_price:.1f}",
                metadata={"position_type": "hedge_entry", "hedge_leg": "call"}
            )
            
            put_signal = TradingSignal(
                symbol=symbol,
                strike=put_strike,
                expiry=expiry,
                option_type=OptionType.PUT,
                action=SignalAction.BUY,  # Long hedge
                quantity=lots,
                reason=f"NIFTY hedge entry: Buy {otm_pct:.1%} OTM put@{put_strike} at ₹{spot_price:.1f}",
                metadata={"position_type": "hedge_entry", "hedge_leg": "put"}
            )
            
            signals.extend([call_signal, put_signal])
            
            # Log hedge entry details
            total_premium = (call_price + put_price) * lots * lot_size
            self.logger.info(f"🛡️  Hedge Entry Details:")
            self.logger.info(f"  ├─ Symbol: {symbol} | Spot: ₹{spot_price:.1f} | Expiry: {expiry}")
            self.logger.info(f"  ├─ Call: BUY {call_strike} @ ₹{call_price:.2f}")
            self.logger.info(f"  ├─ Put: BUY {put_strike} @ ₹{put_price:.2f}")
            self.logger.info(f"  └─ Total Premium: ₹{total_premium:,.0f} | Lots: {lots}")
            
        except Exception as e:
            self.logger.error(f"Error creating hedge entry signals: {e}")
            
        return signals
        
    def _create_hedge_exit_signals(self, current_date: date) -> List[TradingSignal]:
        """Create signals to exit NIFTY hedge position."""
        signals = []
        
        try:
            if not self.hedge_position:
                return signals
                
            position = self.hedge_position
            
            # Create SELL signals to close long hedge positions
            if position.call_quantity > 0 and position.call_strike:
                call_signal = TradingSignal(
                    symbol=position.symbol,
                    strike=position.call_strike,
                    expiry=position.expiry,
                    option_type=OptionType.CALL,
                    action=SignalAction.SELL,  # Sell to close long
                    quantity=position.call_quantity,
                    reason=f"NIFTY hedge exit: Close call@{position.call_strike}",
                    metadata={"position_type": "hedge_exit", "hedge_leg": "call"}
                )
                signals.append(call_signal)
                
            if position.put_quantity > 0 and position.put_strike:
                put_signal = TradingSignal(
                    symbol=position.symbol,
                    strike=position.put_strike,
                    expiry=position.expiry,
                    option_type=OptionType.PUT,
                    action=SignalAction.SELL,  # Sell to close long
                    quantity=position.put_quantity,
                    reason=f"NIFTY hedge exit: Close put@{position.put_strike}",
                    metadata={"position_type": "hedge_exit", "hedge_leg": "put"}
                )
                signals.append(put_signal)
                
            # Calculate final hedge P&L for logging
            final_pnl = self._calculate_position_pnl(position, current_date)
            days_held = (current_date - position.entry_date).days
            
            # Log hedge exit details
            current_call_price = self.data_manager.get_option_price(
                position.symbol, position.call_strike, position.expiry, "call", current_date
            ) if position.call_strike else 0
            
            current_put_price = self.data_manager.get_option_price(
                position.symbol, position.put_strike, position.expiry, "put", current_date
            ) if position.put_strike else 0
            
            self.logger.info(f"🛡️  Hedge Exit Details:")
            if position.call_strike:
                call_pnl = (current_call_price - position.call_premium) * position.call_quantity * position.lot_size
                self.logger.info(f"  ├─ Call: SELL {position.call_strike} @ ₹{current_call_price:.2f} | "
                               f"Entry: ₹{position.call_premium:.2f} | P&L: ₹{call_pnl:,.0f}")
            if position.put_strike:
                put_pnl = (current_put_price - position.put_premium) * position.put_quantity * position.lot_size
                self.logger.info(f"  ├─ Put: SELL {position.put_strike} @ ₹{current_put_price:.2f} | "
                               f"Entry: ₹{position.put_premium:.2f} | P&L: ₹{put_pnl:,.0f}")
            
            self.logger.info(f"  └─ Total Hedge P&L: ₹{final_pnl:,.0f} | Days Held: {days_held}")
            
            # Add to completed positions for tracking
            position.final_pnl = final_pnl
            self.completed_positions.append(position)
            
            # Clear hedge position
            self.hedge_position = None
            
        except Exception as e:
            self.logger.error(f"Error creating hedge exit signals: {e}")
            
        return signals
    
    def _calculate_position_pnl(self, position: PositionState, current_date: date) -> float:
        """Calculate current P&L for a position using weighted average cost basis."""
        total_pnl = 0.0

        try:
            # Calculate call leg P&L using weighted average cost basis
            if position.call_quantity != 0:
                call_pnl = self._calculate_call_leg_pnl(position, current_date)
                total_pnl += call_pnl
            
            # Calculate put leg P&L using weighted average cost basis
            if position.put_quantity != 0:
                put_pnl = self._calculate_put_leg_pnl(position, current_date)
                total_pnl += put_pnl
            
        except Exception as e:
            self.logger.error(f"Error calculating P&L for {position.symbol}: {e}")

        return total_pnl

    def _calculate_call_leg_pnl(self, position: PositionState, current_date: date) -> float:
        """Calculate call leg P&L using weighted average cost basis for multi-entry positions."""
        try:
            # For positions with multiple entries, use weighted average cost
            if len(position.call_entries) > 1 and position.call_weighted_avg_price:
                avg_entry_price = position.call_weighted_avg_price
                self.logger.debug(f"Using weighted avg call price: ₹{avg_entry_price:.2f} ({len(position.call_entries)} entries)")
            elif position.call_premium:
                # Single entry - use original premium
                avg_entry_price = position.call_premium
                self.logger.debug(f"Using single call entry price: ₹{avg_entry_price:.2f}")
            else:
                return 0.0

            # For hedge positions with multiple strikes, we need to calculate current value differently
            if position.position_type == PositionType.HEDGE and len(position.call_entries) > 1:
                # Calculate total current value across all call entries
                total_current_value = 0.0
                for entry in position.call_entries:
                    current_price = self.data_manager.get_option_price(
                        position.symbol, entry['strike'], position.expiry, "call", current_date
                    )
                    if current_price:
                        current_value = current_price * entry['quantity'] * entry['lot_size']
                        total_current_value += current_value

                # P&L = Current Total Value - Total Cost Basis
                call_pnl = total_current_value - position.call_total_cost_basis
                self.logger.debug(f"Multi-entry call P&L: ₹{total_current_value:,.0f} - ₹{position.call_total_cost_basis:,.0f} = ₹{call_pnl:,.0f}")
                return call_pnl

            else:
                # Single strike or single entry - use traditional calculation
                # Get current market price (use first strike if multiple entries exist)
                strike_to_use = position.call_strike
                if position.call_entries and not strike_to_use:
                    strike_to_use = position.call_entries[0]['strike']

                current_call_price = self.data_manager.get_option_price(
                    position.symbol, strike_to_use, position.expiry, "call", current_date
                )

                if current_call_price:
                    # Handle LONG vs SHORT positions
                    if position.position_type == PositionType.HEDGE or position.call_quantity > 0:
                        # LONG position: P&L = (Current Price - Avg Entry Price) × Quantity × Lot Size
                        call_pnl = (current_call_price - avg_entry_price) * abs(position.call_quantity) * position.lot_size
                    else:
                        # SHORT position: P&L = (Avg Entry Price - Current Price) × Quantity × Lot Size
                        call_pnl = (avg_entry_price - current_call_price) * abs(position.call_quantity) * position.lot_size

                    self.logger.debug(f"Call P&L: (₹{current_call_price:.2f} - ₹{avg_entry_price:.2f}) × {abs(position.call_quantity)} × {position.lot_size} = ₹{call_pnl:,.0f}")
                    return call_pnl

        except Exception as e:
            self.logger.error(f"Error calculating call leg P&L: {e}")

        return 0.0

    def _calculate_put_leg_pnl(self, position: PositionState, current_date: date) -> float:
        """Calculate put leg P&L using weighted average cost basis for multi-entry positions."""
        try:
            # For positions with multiple entries, use weighted average cost
            if len(position.put_entries) > 1 and position.put_weighted_avg_price:
                avg_entry_price = position.put_weighted_avg_price
                self.logger.debug(f"Using weighted avg put price: ₹{avg_entry_price:.2f} ({len(position.put_entries)} entries)")
            elif position.put_premium:
                # Single entry - use original premium
                avg_entry_price = position.put_premium
                self.logger.debug(f"Using single put entry price: ₹{avg_entry_price:.2f}")
            else:
                return 0.0

            # For hedge positions with multiple strikes, we need to calculate current value differently
            if position.position_type == PositionType.HEDGE and len(position.put_entries) > 1:
                # Calculate total current value across all put entries
                total_current_value = 0.0
                for entry in position.put_entries:
                    current_price = self.data_manager.get_option_price(
                        position.symbol, entry['strike'], position.expiry, "put", current_date
                    )
                    if current_price:
                        current_value = current_price * entry['quantity'] * entry['lot_size']
                        total_current_value += current_value

                # P&L = Current Total Value - Total Cost Basis
                put_pnl = total_current_value - position.put_total_cost_basis
                self.logger.debug(f"Multi-entry put P&L: ₹{total_current_value:,.0f} - ₹{position.put_total_cost_basis:,.0f} = ₹{put_pnl:,.0f}")
                return put_pnl

            else:
                # Single strike or single entry - use traditional calculation
                # Get current market price (use first strike if multiple entries exist)
                strike_to_use = position.put_strike
                if position.put_entries and not strike_to_use:
                    strike_to_use = position.put_entries[0]['strike']

                current_put_price = self.data_manager.get_option_price(
                    position.symbol, strike_to_use, position.expiry, "put", current_date
                )

                if current_put_price:
                    # Handle LONG vs SHORT positions
                    if position.position_type == PositionType.HEDGE or position.put_quantity > 0:
                        # LONG position: P&L = (Current Price - Avg Entry Price) × Quantity × Lot Size
                        put_pnl = (current_put_price - avg_entry_price) * abs(position.put_quantity) * position.lot_size
                    else:
                        # SHORT position: P&L = (Avg Entry Price - Current Price) × Quantity × Lot Size
                        put_pnl = (avg_entry_price - current_put_price) * abs(position.put_quantity) * position.lot_size

                    self.logger.debug(f"Put P&L: (₹{current_put_price:.2f} - ₹{avg_entry_price:.2f}) × {abs(position.put_quantity)} × {position.lot_size} = ₹{put_pnl:,.0f}")
                    return put_pnl

        except Exception as e:
            self.logger.error(f"Error calculating put leg P&L: {e}")

        return 0.0

    def verify_hedge_pnl_calculation(self, position: PositionState, current_date: date) -> Dict[str, Any]:
        """Comprehensive verification of hedge P&L calculation for debugging."""
        verification = {
            'symbol': position.symbol,
            'position_type': position.position_type.value,
            'verification_date': current_date,
            'call_analysis': {},
            'put_analysis': {},
            'summary': {}
        }

        try:
            # Call leg verification
            if position.call_quantity > 0:
                call_verification = {
                    'total_quantity': position.call_quantity,
                    'entries': len(position.call_entries),
                    'total_cost_basis': position.call_total_cost_basis,
                    'weighted_avg_price': position.call_weighted_avg_price,
                    'entry_details': []
                }

                total_current_value = 0.0
                for i, entry in enumerate(position.call_entries, 1):
                    current_price = self.data_manager.get_option_price(
                        position.symbol, entry['strike'], position.expiry, "call", current_date
                    )
                    if current_price:
                        current_value = current_price * entry['quantity'] * entry['lot_size']
                        total_current_value += current_value

                        entry_pnl = current_value - entry['cost']
                        entry_details = {
                            'entry_num': i,
                            'date': entry['date'],
                            'strike': entry['strike'],
                            'entry_price': entry['price'],
                            'current_price': current_price,
                            'quantity': entry['quantity'],
                            'lot_size': entry['lot_size'],
                            'entry_cost': entry['cost'],
                            'current_value': current_value,
                            'entry_pnl': entry_pnl
                        }
                        call_verification['entry_details'].append(entry_details)

                call_verification['total_current_value'] = total_current_value
                call_verification['calculated_pnl'] = total_current_value - position.call_total_cost_basis
                call_verification['method_pnl'] = self._calculate_call_leg_pnl(position, current_date)
                call_verification['pnl_match'] = abs(call_verification['calculated_pnl'] - call_verification['method_pnl']) < 1.0

                verification['call_analysis'] = call_verification

            # Put leg verification
            if position.put_quantity > 0:
                put_verification = {
                    'total_quantity': position.put_quantity,
                    'entries': len(position.put_entries),
                    'total_cost_basis': position.put_total_cost_basis,
                    'weighted_avg_price': position.put_weighted_avg_price,
                    'entry_details': []
                }

                total_current_value = 0.0
                for i, entry in enumerate(position.put_entries, 1):
                    current_price = self.data_manager.get_option_price(
                        position.symbol, entry['strike'], position.expiry, "put", current_date
                    )
                    if current_price:
                        current_value = current_price * entry['quantity'] * entry['lot_size']
                        total_current_value += current_value

                        entry_pnl = current_value - entry['cost']
                        entry_details = {
                            'entry_num': i,
                            'date': entry['date'],
                            'strike': entry['strike'],
                            'entry_price': entry['price'],
                            'current_price': current_price,
                            'quantity': entry['quantity'],
                            'lot_size': entry['lot_size'],
                            'entry_cost': entry['cost'],
                            'current_value': current_value,
                            'entry_pnl': entry_pnl
                        }
                        put_verification['entry_details'].append(entry_details)

                put_verification['total_current_value'] = total_current_value
                put_verification['calculated_pnl'] = total_current_value - position.put_total_cost_basis
                put_verification['method_pnl'] = self._calculate_put_leg_pnl(position, current_date)
                put_verification['pnl_match'] = abs(put_verification['calculated_pnl'] - put_verification['method_pnl']) < 1.0

                verification['put_analysis'] = put_verification

            # Summary verification
            total_calculated_pnl = verification['call_analysis'].get('calculated_pnl', 0) + verification['put_analysis'].get('calculated_pnl', 0)
            method_total_pnl = self._calculate_position_pnl(position, current_date)

            verification['summary'] = {
                'total_calculated_pnl': total_calculated_pnl,
                'method_total_pnl': method_total_pnl,
                'total_pnl_match': abs(total_calculated_pnl - method_total_pnl) < 1.0,
                'verification_passed': verification['call_analysis'].get('pnl_match', True) and verification['put_analysis'].get('pnl_match', True)
            }

        except Exception as e:
            verification['error'] = str(e)
            self.logger.error(f"Error in P&L verification: {e}")

        return verification

    def log_hedge_pnl_verification(self, position: PositionState, current_date: date) -> None:
        """Log comprehensive P&L verification for hedge positions."""
        verification = self.verify_hedge_pnl_calculation(position, current_date)

        self.logger.info(f"🔍 HEDGE P&L VERIFICATION - {current_date}")
        self.logger.info(f"  Symbol: {verification['symbol']} | Type: {verification['position_type']}")

        if 'call_analysis' in verification and verification['call_analysis']:
            call = verification['call_analysis']
            self.logger.info(f"  📞 CALL LEG ANALYSIS:")
            self.logger.info(f"    ├─ Total Quantity: {call['total_quantity']} | Entries: {call['entries']}")
            self.logger.info(f"    ├─ Total Cost Basis: ₹{call['total_cost_basis']:,.0f}")
            self.logger.info(f"    ├─ Weighted Avg Price: ₹{call['weighted_avg_price']:.2f}")
            self.logger.info(f"    ├─ Current Total Value: ₹{call['total_current_value']:,.0f}")
            self.logger.info(f"    ├─ Calculated P&L: ₹{call['calculated_pnl']:,.0f}")
            self.logger.info(f"    ├─ Method P&L: ₹{call['method_pnl']:,.0f}")
            self.logger.info(f"    └─ P&L Match: {'✅' if call['pnl_match'] else '❌'}")

            for entry in call['entry_details']:
                self.logger.info(f"      Entry {entry['entry_num']}: {entry['strike']} @ ₹{entry['entry_price']:.2f} → ₹{entry['current_price']:.2f} | P&L: ₹{entry['entry_pnl']:,.0f}")

        if 'put_analysis' in verification and verification['put_analysis']:
            put = verification['put_analysis']
            self.logger.info(f"  📱 PUT LEG ANALYSIS:")
            self.logger.info(f"    ├─ Total Quantity: {put['total_quantity']} | Entries: {put['entries']}")
            self.logger.info(f"    ├─ Total Cost Basis: ₹{put['total_cost_basis']:,.0f}")
            self.logger.info(f"    ├─ Weighted Avg Price: ₹{put['weighted_avg_price']:.2f}")
            self.logger.info(f"    ├─ Current Total Value: ₹{put['total_current_value']:,.0f}")
            self.logger.info(f"    ├─ Calculated P&L: ₹{put['calculated_pnl']:,.0f}")
            self.logger.info(f"    ├─ Method P&L: ₹{put['method_pnl']:,.0f}")
            self.logger.info(f"    └─ P&L Match: {'✅' if put['pnl_match'] else '❌'}")

            for entry in put['entry_details']:
                self.logger.info(f"      Entry {entry['entry_num']}: {entry['strike']} @ ₹{entry['entry_price']:.2f} → ₹{entry['current_price']:.2f} | P&L: ₹{entry['entry_pnl']:,.0f}")

        summary = verification['summary']
        self.logger.info(f"  📊 SUMMARY:")
        self.logger.info(f"    ├─ Total Calculated P&L: ₹{summary['total_calculated_pnl']:,.0f}")
        self.logger.info(f"    ├─ Method Total P&L: ₹{summary['method_total_pnl']:,.0f}")
        self.logger.info(f"    ├─ Total P&L Match: {'✅' if summary['total_pnl_match'] else '❌'}")
        self.logger.info(f"    └─ Verification Status: {'✅ PASSED' if summary['verification_passed'] else '❌ FAILED'}")

        if not summary['verification_passed']:
            self.logger.error(f"🚨 P&L VERIFICATION FAILED - Manual review required!")
    
    def _calculate_leg_pnl(self, position: PositionState, leg: str, current_date: date) -> Tuple[float, float]:
        """Calculate P&L and profit percentage for a specific leg.
        
        Returns:
            Tuple[float, float]: (pnl_amount, profit_percentage)
        """
        
        if leg == "call" and position.call_quantity != 0 and position.call_strike:
            current_price = self.data_manager.get_option_price(
                position.symbol, position.call_strike, position.expiry, "call", current_date
            )
            if current_price and position.call_premium:
                # Handle both LONG and SHORT positions correctly
                if position.position_type == PositionType.HEDGE or position.call_quantity > 0:
                    # LONG position: profit when current price > entry price
                    pnl_per_unit = current_price - position.call_premium
                else:
                    # SHORT position: profit when current price < entry price
                    pnl_per_unit = position.call_premium - current_price
                
                pnl = pnl_per_unit * abs(position.call_quantity)
                pnl *= position.lot_size
                profit_pct = pnl_per_unit / position.call_premium
                return pnl, profit_pct
        
        elif leg == "put" and position.put_quantity != 0 and position.put_strike:
            current_price = self.data_manager.get_option_price(
                position.symbol, position.put_strike, position.expiry, "put", current_date
            )
            if current_price and position.put_premium:
                # Handle both LONG and SHORT positions correctly
                if position.position_type == PositionType.HEDGE or position.put_quantity > 0:
                    # LONG position: profit when current price > entry price
                    pnl_per_unit = current_price - position.put_premium
                else:
                    # SHORT position: profit when current price < entry price
                    pnl_per_unit = position.put_premium - current_price
                
                pnl = pnl_per_unit * abs(position.put_quantity)
                pnl *= position.lot_size
                profit_pct = pnl_per_unit / position.put_premium
                return pnl, profit_pct
        
        return 0.0, 0.0
    
    def _calculate_total_portfolio_pnl(self, current_date: date) -> float:
        """Calculate total portfolio P&L."""
        total_pnl = 0.0
        
        for position in self.positions.values():
            position_pnl = self._calculate_position_pnl(position, current_date)
            total_pnl += position_pnl
        
        # Add hedge position P&L if exists
        if self.hedge_position:
            hedge_pnl = self._calculate_position_pnl(self.hedge_position, current_date)
            total_pnl += hedge_pnl
        
        return total_pnl
    
    def log_position_status(self, position: PositionState, current_date: date) -> None:
        """Log current position status with MTM details."""
        try:
            current_spot = self.data_manager.get_stock_price(position.symbol, current_date)
            self.logger.debug(f"📊 POSITION STATUS: {position.symbol} {position.position_type.value}")
            self.logger.debug(f"  ├─ Spot: ₹{current_spot:.2f} | Entry: ₹{position.entry_spot_price:.2f} | Move: ₹{current_spot - position.entry_spot_price:+.2f}")
            
            if position.call_quantity != 0 and position.call_strike:
                current_call_price = self.data_manager.get_option_price(
                    position.symbol, position.call_strike, position.expiry, "call", current_date
                )
                if current_call_price:
                    call_move = current_call_price - position.call_premium
                    self.logger.debug(f"  ├─ Call@{position.call_strike}: ₹{current_call_price:.2f} (Entry: ₹{position.call_premium:.2f}, Move: ₹{call_move:+.2f})")
            
            if position.put_quantity != 0 and position.put_strike:
                current_put_price = self.data_manager.get_option_price(
                    position.symbol, position.put_strike, position.expiry, "put", current_date
                )
                if current_put_price:
                    put_move = current_put_price - position.put_premium
                    self.logger.debug(f"  ├─ Put@{position.put_strike}: ₹{current_put_price:.2f} (Entry: ₹{position.put_premium:.2f}, Move: ₹{put_move:+.2f})")
            
            unrealized_pnl = self._calculate_position_pnl(position, current_date)
            days_held = (current_date - position.entry_date).days
            self.logger.debug(f"  └─ Unrealized P&L: ₹{unrealized_pnl:,.0f} | Days: {days_held} | Adjustments: {position.adjustment_count}")
            
        except Exception as e:
            self.logger.error(f"Error logging position status: {e}")
    
    def _update_position_mtm(self, position: PositionState, current_date: date) -> None:
        """Update position with current market prices and P&L."""
        try:
            # Get current spot price
            current_spot = self.data_manager.get_stock_price(position.symbol, current_date)
            if current_spot:
                position.current_spot_price = current_spot
            else:
                position.current_spot_price = position.entry_spot_price  # Fallback
            
            # Update call premium if holding call position
            if position.call_quantity != 0 and position.call_strike:
                call_price = self.data_manager.get_option_price(
                    position.symbol, position.call_strike, position.expiry, "call", current_date
                )
                position.current_call_premium = call_price
            
            # Update put premium if holding put position
            if position.put_quantity != 0 and position.put_strike:
                put_price = self.data_manager.get_option_price(
                    position.symbol, position.put_strike, position.expiry, "put", current_date
                )
                position.current_put_premium = put_price
            
            # Calculate and store current unrealized P&L
            position.unrealized_pnl = self._calculate_position_pnl(position, current_date)
            
            # Add to daily P&L history
            daily_entry = {
                'date': current_date,
                'spot_price': position.current_spot_price,
                'call_premium': position.current_call_premium,
                'put_premium': position.current_put_premium,
                'unrealized_pnl': position.unrealized_pnl,
                'position_type': position.position_type.value,
                'adjustment_count': position.adjustment_count
            }
            
            # Avoid duplicate entries for the same date
            if not position.daily_pnl_history or position.daily_pnl_history[-1]['date'] != current_date:
                position.daily_pnl_history.append(daily_entry)
                
        except Exception as e:
            self.logger.error(f"Error updating position MTM for {position.symbol}: {e}")
    
    def _calculate_monthly_pnl(self) -> float:
        """Calculate P&L for the previous month."""
        # This would typically look at realized P&L from closed positions
        # For now, return 0 as placeholder
        return 0.0
    
    def _calculate_trigger_distance(self, position: PositionState, direction: str, current_date: date) -> float:
        """Calculate distance to adjustment trigger levels.
        
        Returns:
            float: Percentage distance to trigger (positive = above trigger, negative = below trigger)
        """
        try:
            current_spot = self.data_manager.get_stock_price(position.symbol, current_date)
            if not current_spot:
                current_spot = position.current_spot_price
            
            buffer = self.strategy_config.adjustment_trigger_buffer_pct
            
            if direction == 'upside':
                if position.position_type == PositionType.STRANGLE and position.call_strike:
                    trigger_level = position.call_strike * (1 + buffer)
                elif position.position_type == PositionType.BEARISH and position.call_strike:
                    trigger_level = position.call_strike * (1 + buffer)
                else:
                    return 0.0
                    
                # Return percentage distance (negative means still below trigger)
                return (current_spot - trigger_level) / trigger_level
                
            elif direction == 'downside':
                if position.position_type == PositionType.STRANGLE and position.put_strike:
                    trigger_level = position.put_strike * (1 - buffer)
                elif position.position_type == PositionType.BULLISH and position.put_strike:
                    trigger_level = position.put_strike * (1 - buffer)
                else:
                    return 0.0
                    
                # Return percentage distance (negative means still above trigger)
                return (trigger_level - current_spot) / trigger_level
                
        except Exception as e:
            self.logger.error(f"Error calculating trigger distance: {e}")
            
        return 0.0
    
    def _get_symbol_analytics(self, symbol: str, current_date: date) -> Dict[str, Any]:
        """Get analytics for a specific symbol with individual leg performance."""
        analytics = {}
        
        if symbol in self.positions:
            position = self.positions[symbol]
            
            # Calculate individual leg P&L and profit percentages
            call_pnl, call_profit_pct = self._calculate_leg_pnl(position, "call", current_date)
            put_pnl, put_profit_pct = self._calculate_leg_pnl(position, "put", current_date)
            
            analytics.update({
                'position_type': position.position_type.value,
                'entry_date': position.entry_date,
                'expiry': position.expiry,
                'days_to_expiry': (position.expiry - current_date).days,
                'adjustment_count': position.adjustment_count,
                
                # Overall position
                'total_unrealized_pnl': call_pnl + put_pnl,
                'margin_deployed': position.margin_deployed,
                
                # Call leg analytics
                'call_strike': position.call_strike,
                'call_entry_premium': position.call_premium,
                'call_current_premium': position.current_call_premium,
                'call_quantity': position.call_quantity,
                'call_pnl': call_pnl,
                'call_profit_pct': call_profit_pct,
                'call_profit_target_hit': call_profit_pct >= self.strategy_config.leg_profit_target_pct if call_profit_pct > 0 else False,
                
                # Put leg analytics
                'put_strike': position.put_strike,
                'put_entry_premium': position.put_premium,
                'put_current_premium': position.current_put_premium,
                'put_quantity': position.put_quantity,
                'put_pnl': put_pnl,
                'put_profit_pct': put_profit_pct,
                'put_profit_target_hit': put_profit_pct >= self.strategy_config.leg_profit_target_pct if put_profit_pct > 0 else False,
                
                # Current market
                'current_spot': position.current_spot_price,
                'entry_spot': position.entry_spot_price,
                'spot_move_pct': (position.current_spot_price - position.entry_spot_price) / position.entry_spot_price if position.entry_spot_price > 0 else 0,
                
                # Risk metrics
                'prev_month_high': position.prev_month_high,
                'prev_month_low': position.prev_month_low,
                'distance_to_upside_trigger': self._calculate_trigger_distance(position, 'upside', current_date),
                'distance_to_downside_trigger': self._calculate_trigger_distance(position, 'downside', current_date)
            })
        else:
            analytics['position_type'] = 'none'
        
        return analytics
    
    def _get_portfolio_analytics(self, current_date: date) -> Dict[str, Any]:
        """Get portfolio-level analytics."""
        total_pnl = self._calculate_total_portfolio_pnl(current_date)
        active_positions = len(self.positions)
        
        win_rate = (self.winning_trades / self.total_trades * 100) if self.total_trades > 0 else 0
        
        return {
            'total_pnl': total_pnl,
            'active_positions': active_positions,
            'total_trades': self.total_trades,
            'winning_trades': self.winning_trades,
            'win_rate_pct': win_rate,
            'capital_deployed': sum(p.margin_deployed for p in self.positions.values())
        }
    
    def on_end_of_day(self, current_date: date, portfolio) -> None:
        """End-of-day processing and logging."""
        try:
            # Log daily position status for each active position
            for symbol, position in self.positions.items():
                self._update_position_mtm(position, current_date)
                self.log_position_status(position, current_date)
            
            # Log portfolio summary if there are active positions
            if self.positions:
                total_pnl = self._calculate_total_portfolio_pnl(current_date)
                total_margin = sum(p.margin_deployed for p in self.positions.values())
                self.logger.debug(f"📋 PORTFOLIO SUMMARY: Total P&L: ₹{total_pnl:,.0f} | Margin: ₹{total_margin:,.0f} | Positions: {len(self.positions)}")
                
        except Exception as e:
            self.logger.error(f"Error in end_of_day processing: {e}")
    
    def _log_position_summary(self, position: PositionState, close_date: date) -> None:
        """Log comprehensive position summary when fully closed."""
        try:
            days_held = (close_date - position.entry_date).days
            premium_collected = position.metadata.get('premium_collected', 0)
            
            # Calculate different return metrics
            premium_retention = (position.final_pnl / premium_collected * 100) if premium_collected > 0 else 0
            return_on_margin = (position.final_pnl / position.margin_deployed * 100) if position.margin_deployed > 0 else 0
            return_on_exposure = (position.final_pnl / position.exposure * 100) if position.exposure > 0 else 0
            
            self.logger.info("=" * 80)
            self.logger.info(f"📊 POSITION SUMMARY: {position.symbol} ({position.entry_date} → {close_date})")
            self.logger.info("=" * 80)
            self.logger.info(f"Position Type: {position.position_type.value.upper()} | Days Held: {days_held}")
            self.logger.info(f"Entry Spot: ₹{position.entry_spot_price:.2f} | Exit Spot: ₹{position.current_spot_price:.2f}")
            
            # Leg breakdown
            if position.call_quantity != 0:
                call_entry_value = position.call_premium * position.lot_size
                call_return_pct = (position.call_pnl / call_entry_value * 100) if call_entry_value > 0 else 0
                self.logger.info(f"├─ CALL@{position.call_strike}: P&L ₹{position.call_pnl:,.0f} ({call_return_pct:+.1f}%)")
            
            if position.put_quantity != 0:
                put_entry_value = position.put_premium * position.lot_size  
                put_return_pct = (position.put_pnl / put_entry_value * 100) if put_entry_value > 0 else 0
                self.logger.info(f"├─ PUT@{position.put_strike}: P&L ₹{position.put_pnl:,.0f} ({put_return_pct:+.1f}%)")
            
            # Financial Summary with clear metrics
            win_status = "🎉 WIN" if position.final_pnl > 0 else "💸 LOSS"
            self.logger.info(f"├─ Premium Collected: ₹{premium_collected:,.0f}")
            self.logger.info(f"├─ Margin Deployed: ₹{position.margin_deployed:,.0f}")
            self.logger.info(f"├─ Exposure: ₹{position.exposure:,.0f}")
            self.logger.info(f"├─ Total P&L: ₹{position.final_pnl:,.0f}")
            self.logger.info(f"├─ Premium Retention: {premium_retention:+.1f}% (kept ₹{position.final_pnl:,.0f} of ₹{premium_collected:,.0f})")
            self.logger.info(f"├─ Return on Margin: {return_on_margin:+.1f}%")
            self.logger.info(f"└─ Return on Exposure: {return_on_exposure:+.1f}% | Status: {win_status}")
            self.logger.info("=" * 80)
            
        except Exception as e:
            self.logger.error(f"Error logging position summary: {e}")
    
    def _log_monthly_summary(self, current_date: date) -> None:
        """Log monthly performance summary."""
        try:
            if not self.current_month:
                return
                
            year, month = self.current_month
            month_name = current_date.replace(day=1).strftime('%B %Y')
            
            # Calculate monthly stats
            monthly_positions = [p for p in self.completed_positions 
                               if p.entry_date.year == year and p.entry_date.month == month]
            
            if not monthly_positions:
                self.logger.info(f"📅 {month_name}: No positions completed")
                return
            
            total_pnl = sum(p.final_pnl for p in monthly_positions)
            wins = len([p for p in monthly_positions if p.final_pnl > 0])
            losses = len(monthly_positions) - wins
            win_rate = (wins / len(monthly_positions) * 100) if monthly_positions else 0
            
            best_trade = max(monthly_positions, key=lambda p: p.final_pnl) if monthly_positions else None
            worst_trade = min(monthly_positions, key=lambda p: p.final_pnl) if monthly_positions else None
            
            self.logger.info("\n" + "🗓️ " * 20 + " MONTHLY SUMMARY " + "🗓️ " * 20)
            self.logger.info(f"Month: {month_name}")
            self.logger.info(f"Positions: {len(monthly_positions)} | Wins: {wins} | Losses: {losses}")
            self.logger.info(f"Win Rate: {win_rate:.1f}% | Total P&L: ₹{total_pnl:,.0f}")
            
            if best_trade:
                self.logger.info(f"Best Trade: {best_trade.symbol} +₹{best_trade.final_pnl:,.0f}")
            if worst_trade:
                self.logger.info(f"Worst Trade: {worst_trade.symbol} ₹{worst_trade.final_pnl:,.0f}")
            
            self.logger.info("🗓️ " * 65 + "\n")
            
            # Store monthly stats
            self.monthly_stats[self.current_month] = {
                'positions': len(monthly_positions),
                'wins': wins,
                'losses': losses,
                'win_rate': win_rate,
                'total_pnl': total_pnl,
                'best_trade': best_trade.final_pnl if best_trade else 0,
                'worst_trade': worst_trade.final_pnl if worst_trade else 0
            }
            
        except Exception as e:
            self.logger.error(f"Error logging monthly summary: {e}")

    def _log_monthly_position_summary(self, current_date: date) -> None:
        """Log comprehensive position entry summary for the month."""
        try:
            if not hasattr(self, 'entries_this_month') or not self.entries_this_month:
                return

            year, month = self.current_month
            month_name = current_date.replace(day=1, month=month).strftime('%B %Y')

            # Count successful entries vs rejections
            successful_entries = 0
            rejections = {}
            total_stocks = len(self.strategy_config.stock_list)

            for symbol, entry_status in self.entries_this_month.items():
                if entry_status is True:
                    successful_entries += 1
                elif isinstance(entry_status, str) and entry_status.startswith("REJECTED:"):
                    reason = entry_status.replace("REJECTED: ", "")
                    if reason not in rejections:
                        rejections[reason] = []
                    rejections[reason].append(symbol)

            # Calculate statistics
            total_attempted = len(self.entries_this_month)
            not_attempted = total_stocks - total_attempted
            rejection_count = total_attempted - successful_entries
            success_rate = (successful_entries / total_stocks * 100) if total_stocks > 0 else 0

            self.logger.info(f"\n📊 MONTHLY POSITION SUMMARY - {month_name}")
            self.logger.info(f"{'='*60}")
            self.logger.info(f"Total Stocks in Universe: {total_stocks}")
            self.logger.info(f"Entry Attempts: {total_attempted}")
            self.logger.info(f"Successful Entries: {successful_entries}")
            self.logger.info(f"Rejections: {rejection_count}")
            self.logger.info(f"Not Attempted: {not_attempted}")
            self.logger.info(f"Success Rate: {success_rate:.1f}%")

            # Detail rejection reasons
            if rejections:
                self.logger.info(f"\n🚫 REJECTION BREAKDOWN:")
                for reason, symbols in rejections.items():
                    self.logger.info(f"  ├─ {reason}: {len(symbols)} stocks")
                    symbol_list = ', '.join(symbols)
                    if len(symbol_list) > 80:  # Truncate long lists
                        symbol_list = symbol_list[:77] + "..."
                    self.logger.info(f"  │   └─ Stocks: {symbol_list}")

            # Hedge information
            if hasattr(self, 'hedge_position') and self.hedge_position:
                hedge_qty = self.hedge_position.call_quantity
                self.logger.info(f"\n🛡️  HEDGE STATUS:")
                self.logger.info(f"  ├─ NIFTY Hedge Quantity: {hedge_qty} lot{'s' if hedge_qty != 1 else ''}")
                self.logger.info(f"  └─ Coverage for {successful_entries} active positions")

            self.logger.info(f"{'='*60}\n")

        except Exception as e:
            self.logger.error(f"Error logging monthly position summary: {e}")

    def _store_rejection(self, symbol: str, current_date: date, rejection_reason: str) -> None:
        """Store rejection information for HTML reporting."""
        try:
            date_key = current_date.isoformat()
            if date_key not in self.rejection_log:
                self.rejection_log[date_key] = {}

            self.rejection_log[date_key][symbol] = {
                'rejection_reason': rejection_reason,
                'rejection_date': date_key,
                'current_spot': self.data_manager.get_stock_price(symbol, current_date) or 0.0
            }

            # Debug log
            self.logger.debug(f"📝 STORED REJECTION: {symbol} on {date_key} -> {rejection_reason}")

        except Exception as e:
            self.logger.error(f"Error storing rejection for {symbol}: {e}")

    def _should_rebalance_hedge_position(self, current_date: date) -> bool:
        """Check if hedge position should be rebalanced based on portfolio exposure changes."""
        try:
            if not self.hedge_position:
                return False

            # Check if directional hedge rebalancing is enabled
            if not self.strategy_config.enable_directional_hedge_rebalancing:
                self.logger.debug(f"Directional hedge rebalancing disabled in configuration")
                return False

            # Only rebalance on specific days of the month (Days 2-3)
            month_start = date(current_date.year, current_date.month, 1)
            trading_dates = self.data_manager.get_trading_dates(month_start, current_date)
            trading_day_of_month = len(trading_dates)

            # Rebalance on Days 2-3 when most stock positions should be established
            if trading_day_of_month not in [2, 3]:
                return False

            # Prevent excessive rebalancing (max once per day)
            if self.last_hedge_rebalance_date == current_date:
                return False

            # Only rebalance if we have sufficient active positions
            if len(self.positions) < 2:
                self.logger.debug(f"Hedge rebalancing skipped: Only {len(self.positions)} active positions")
                return False

            # Calculate current vs required hedge lots
            current_hedge_lots = self._get_current_hedge_lots()
            required_hedge_lots = self._calculate_required_hedge_lots(current_date)

            if current_hedge_lots <= 0 or required_hedge_lots <= 0:
                return False

            # Calculate rebalancing threshold (configurable percentage triggers rebalance)
            rebalance_threshold = self.strategy_config.directional_rebalance_threshold_pct
            lots_difference = abs(required_hedge_lots - current_hedge_lots)
            difference_pct = lots_difference / current_hedge_lots

            if difference_pct >= rebalance_threshold:
                self.logger.info(f"🔄 HEDGE REBALANCE TRIGGER:")
                self.logger.info(f"  ├─ Current Hedge: {current_hedge_lots} lots")
                self.logger.info(f"  ├─ Required Hedge: {required_hedge_lots} lots")
                self.logger.info(f"  ├─ Difference: {lots_difference} lots ({difference_pct:.1%})")
                self.logger.info(f"  └─ Threshold: {rebalance_threshold:.1%} - REBALANCING TRIGGERED")
                return True

            self.logger.debug(f"Hedge rebalancing not needed: {difference_pct:.1%} difference < {rebalance_threshold:.1%} threshold")
            return False

        except Exception as e:
            self.logger.error(f"Error checking hedge rebalance condition: {e}")
            return False

    def _get_current_hedge_lots(self) -> int:
        """Get the current total hedge lots across all hedge positions."""
        if not self.hedge_position:
            return 0

        # For now, we track hedge as a single position, but this could be extended
        # to track multiple hedge entries if needed
        return max(self.hedge_position.call_quantity, self.hedge_position.put_quantity)

    def _calculate_directional_exposure(self, current_date: date) -> Tuple[float, float]:
        """Calculate separate CALL and PUT exposure from active portfolio positions.

        Returns:
            Tuple[float, float]: (call_exposure, put_exposure)
        """
        call_exposure = 0.0
        put_exposure = 0.0

        try:
            for position in self.positions.values():
                # Calculate exposure based on position type and active legs
                if position.position_type == PositionType.STRANGLE:
                    # Strangle: both CALL and PUT exposure
                    if position.call_quantity != 0:
                        call_exposure += position.exposure / 2  # Split exposure between legs
                    if position.put_quantity != 0:
                        put_exposure += position.exposure / 2

                elif position.position_type == PositionType.BULLISH:
                    # Bullish (short put only): PUT exposure
                    if position.put_quantity != 0:
                        put_exposure += position.exposure

                elif position.position_type == PositionType.BEARISH:
                    # Bearish (short call only): CALL exposure
                    if position.call_quantity != 0:
                        call_exposure += position.exposure

            self.logger.debug(f"Directional exposure: CALL ₹{call_exposure:,.0f}, PUT ₹{put_exposure:,.0f}")

        except Exception as e:
            self.logger.error(f"Error calculating directional exposure: {e}")

        return call_exposure, put_exposure

    def _calculate_required_hedge_lots_directional(self, current_date: date) -> Tuple[int, int]:
        """Calculate required hedge lots separately for CALL and PUT legs.

        Returns:
            Tuple[int, int]: (required_call_lots, required_put_lots)
        """
        try:
            if not self.hedge_position:
                return 0, 0

            symbol = self.strategy_config.hedge_symbol
            spot_price = self.data_manager.get_stock_price(symbol, current_date)
            lot_size = self.data_manager.get_lot_size(symbol, current_date)

            if not spot_price or not lot_size:
                return 0, 0

            # Get directional exposure
            call_exposure, put_exposure = self._calculate_directional_exposure(current_date)

            # Calculate hedge lots for each direction
            hedge_coverage_ratio = self.strategy_config.hedge_coverage_ratio
            nifty_exposure_per_lot = spot_price * lot_size

            # CALL hedge lots based on CALL exposure
            if call_exposure > 0:
                call_lots = max(1, int((call_exposure * hedge_coverage_ratio) / nifty_exposure_per_lot))
                call_lots = min(call_lots, self.strategy_config.max_hedge_lots_per_leg)
            else:
                call_lots = 0

            # PUT hedge lots based on PUT exposure
            if put_exposure > 0:
                put_lots = max(1, int((put_exposure * hedge_coverage_ratio) / nifty_exposure_per_lot))
                put_lots = min(put_lots, self.strategy_config.max_hedge_lots_per_leg)
            else:
                put_lots = 0

            self.logger.debug(f"Required directional hedge: CALL {call_lots} lots (₹{call_exposure:,.0f}), PUT {put_lots} lots (₹{put_exposure:,.0f})")
            return call_lots, put_lots

        except Exception as e:
            self.logger.error(f"Error calculating directional hedge lots: {e}")
            return 0, 0

    def _calculate_required_hedge_lots(self, current_date: date) -> int:
        """Calculate the required hedge lots based on current portfolio exposure (legacy method)."""
        try:
            call_lots, put_lots = self._calculate_required_hedge_lots_directional(current_date)
            total_lots = max(call_lots, put_lots)  # Use maximum for backward compatibility
            return total_lots

        except Exception as e:
            self.logger.error(f"Error calculating required hedge lots: {e}")
            return 0

    def _create_hedge_rebalance_signals(self, current_date: date) -> List[TradingSignal]:
        """Create signals to rebalance existing NIFTY hedge position with directional logic."""
        signals = []

        try:
            if not self.hedge_position:
                self.logger.warning(f"No hedge position to rebalance on {current_date}")
                return signals

            # Get current directional hedge requirements
            required_call_lots, required_put_lots = self._calculate_required_hedge_lots_directional(current_date)
            current_call_lots = self.hedge_position.call_quantity if self.hedge_position.call_quantity > 0 else 0
            current_put_lots = self.hedge_position.put_quantity if self.hedge_position.put_quantity > 0 else 0

            # Log directional rebalancing analysis
            self.logger.info(f"🔄 DIRECTIONAL HEDGE REBALANCING - {current_date}")
            self.logger.info(f"  ├─ Current CALL Hedge: {current_call_lots} lots")
            self.logger.info(f"  ├─ Required CALL Hedge: {required_call_lots} lots")
            self.logger.info(f"  ├─ Current PUT Hedge: {current_put_lots} lots")
            self.logger.info(f"  ├─ Required PUT Hedge: {required_put_lots} lots")

            symbol = self.strategy_config.hedge_symbol
            position = self.hedge_position

            # Get current NIFTY spot price for fresh strike calculation
            current_spot = self.data_manager.get_stock_price(symbol, current_date)
            if not current_spot:
                self.logger.error(f"Cannot get current NIFTY spot price for rebalancing")
                return signals

            # Handle CALL hedge rebalancing
            call_signals = self._handle_call_hedge_rebalancing(
                current_date, symbol, position, current_spot, current_call_lots, required_call_lots
            )
            signals.extend(call_signals)

            # Handle PUT hedge rebalancing
            put_signals = self._handle_put_hedge_rebalancing(
                current_date, symbol, position, current_spot, current_put_lots, required_put_lots
            )
            signals.extend(put_signals)

            # Record rebalancing activity for tracking
            if signals:
                self.hedge_rebalance_history[current_date] = {
                    'previous_call_lots': current_call_lots,
                    'previous_put_lots': current_put_lots,
                    'new_call_lots': required_call_lots,
                    'new_put_lots': required_put_lots,
                    'signals_generated': len(signals),
                    'active_positions': len(self.positions),
                    'call_exposure': self._calculate_directional_exposure(current_date)[0],
                    'put_exposure': self._calculate_directional_exposure(current_date)[1]
                }

                # Update last rebalance date to prevent excessive rebalancing
                self.last_hedge_rebalance_date = current_date

                # Final confirmation log
                final_call_lots = self.hedge_position.call_quantity if self.hedge_position.call_quantity > 0 else 0
                final_put_lots = self.hedge_position.put_quantity if self.hedge_position.put_quantity > 0 else 0
                self.logger.info(f"🎯 DIRECTIONAL HEDGE REBALANCING COMPLETE:")
                self.logger.info(f"  ├─ CALL: {current_call_lots} → {final_call_lots} lots")
                self.logger.info(f"  ├─ PUT: {current_put_lots} → {final_put_lots} lots")
                self.logger.info(f"  └─ Signals Generated: {len(signals)}")

        except Exception as e:
            self.logger.error(f"Error creating hedge rebalance signals: {e}")

        return signals

    def _handle_call_hedge_rebalancing(self, current_date: date, symbol: str, position: PositionState,
                                     current_spot: float, current_lots: int, required_lots: int) -> List[TradingSignal]:
        """Handle CALL hedge rebalancing logic."""
        signals = []

        try:
            lots_difference = required_lots - current_lots

            if lots_difference > 0:
                # Need to INCREASE CALL hedge
                self.logger.info(f"  ├─ CALL Action: INCREASE by {lots_difference} lots")
                call_signals = self._create_hedge_buy_signals(
                    current_date, symbol, position, current_spot, "call", lots_difference
                )
                signals.extend(call_signals)

            elif lots_difference < 0:
                # Need to DECREASE CALL hedge
                abs_difference = abs(lots_difference)
                self.logger.info(f"  ├─ CALL Action: DECREASE by {abs_difference} lots")
                call_signals = self._create_hedge_sell_signals(
                    current_date, symbol, position, "call", abs_difference
                )
                signals.extend(call_signals)

            elif required_lots == 0 and current_lots > 0:
                # Need to EXIT all CALL hedge positions
                self.logger.info(f"  ├─ CALL Action: EXIT all {current_lots} lots (no CALL exposure)")
                call_signals = self._create_hedge_exit_signals_by_leg(
                    current_date, symbol, position, "call"
                )
                signals.extend(call_signals)

            else:
                self.logger.info(f"  ├─ CALL Action: NO CHANGE ({current_lots} lots)")

        except Exception as e:
            self.logger.error(f"Error handling call hedge rebalancing: {e}")

        return signals

    def _handle_put_hedge_rebalancing(self, current_date: date, symbol: str, position: PositionState,
                                    current_spot: float, current_lots: int, required_lots: int) -> List[TradingSignal]:
        """Handle PUT hedge rebalancing logic."""
        signals = []

        try:
            lots_difference = required_lots - current_lots

            if lots_difference > 0:
                # Need to INCREASE PUT hedge
                self.logger.info(f"  ├─ PUT Action: INCREASE by {lots_difference} lots")
                put_signals = self._create_hedge_buy_signals(
                    current_date, symbol, position, current_spot, "put", lots_difference
                )
                signals.extend(put_signals)

            elif lots_difference < 0:
                # Need to DECREASE PUT hedge
                abs_difference = abs(lots_difference)
                self.logger.info(f"  ├─ PUT Action: DECREASE by {abs_difference} lots")
                put_signals = self._create_hedge_sell_signals(
                    current_date, symbol, position, "put", abs_difference
                )
                signals.extend(put_signals)

            elif required_lots == 0 and current_lots > 0:
                # Need to EXIT all PUT hedge positions
                self.logger.info(f"  ├─ PUT Action: EXIT all {current_lots} lots (no PUT exposure)")
                put_signals = self._create_hedge_exit_signals_by_leg(
                    current_date, symbol, position, "put"
                )
                signals.extend(put_signals)

            else:
                self.logger.info(f"  ├─ PUT Action: NO CHANGE ({current_lots} lots)")

        except Exception as e:
            self.logger.error(f"Error handling put hedge rebalancing: {e}")

        return signals

    def _create_hedge_buy_signals(self, current_date: date, symbol: str, position: PositionState,
                                current_spot: float, leg_type: str, quantity: int) -> List[TradingSignal]:
        """Create BUY signals for hedge rebalancing (increase hedge exposure)."""
        signals = []

        try:
            # Calculate fresh 4% OTM strikes
            otm_pct = self.strategy_config.hedge_otm_pct

            if leg_type == "call":
                target_price = current_spot * (1 + otm_pct)
                strike = self.data_manager.find_closest_strike(symbol, target_price, position.expiry, current_date)
                option_type = OptionType.CALL
            else:  # put
                target_price = current_spot * (1 - otm_pct)
                strike = self.data_manager.find_closest_strike(symbol, target_price, position.expiry, current_date)
                option_type = OptionType.PUT

            if not strike:
                self.logger.error(f"Cannot find {leg_type} strike for hedge rebalancing")
                return signals

            price = self.data_manager.get_option_price(symbol, strike, position.expiry, leg_type, current_date)
            if not price:
                self.logger.warning(f"Cannot get {leg_type} price for hedge rebalancing")
                return signals

            # Create BUY signal
            signal = TradingSignal(
                symbol=symbol,
                strike=strike,
                expiry=position.expiry,
                option_type=option_type,
                action=SignalAction.BUY,
                quantity=quantity,
                reason=f"Directional hedge rebalance: Buy {otm_pct:.1%} OTM {leg_type}@{strike} (+{quantity} lots)",
                metadata={"position_type": "directional_hedge_rebalance", "hedge_leg": leg_type, "action": "increase"}
            )
            signals.append(signal)

            # Update position cost basis tracking
            if leg_type == "call":
                position.add_call_entry(current_date, strike, price, quantity, position.lot_size)
                self.logger.info(f"    └─ BUY {quantity} Call@{strike} @ ₹{price:.2f} (Fresh {otm_pct:.1%} OTM)")
            else:
                position.add_put_entry(current_date, strike, price, quantity, position.lot_size)
                self.logger.info(f"    └─ BUY {quantity} Put@{strike} @ ₹{price:.2f} (Fresh {otm_pct:.1%} OTM)")

        except Exception as e:
            self.logger.error(f"Error creating hedge buy signals for {leg_type}: {e}")

        return signals

    def _create_hedge_sell_signals(self, current_date: date, symbol: str, position: PositionState,
                                 leg_type: str, quantity: int) -> List[TradingSignal]:
        """Create SELL signals for hedge rebalancing (decrease hedge exposure)."""
        signals = []

        try:
            # For simplicity, sell from the most recent entries first (LIFO)
            # In a more sophisticated system, we might optimize which positions to close

            if leg_type == "call" and position.call_entries:
                strike = position.call_entries[-1]['strike']  # Most recent entry
                option_type = OptionType.CALL
                most_recent_entry = position.call_entries[-1]
            elif leg_type == "put" and position.put_entries:
                strike = position.put_entries[-1]['strike']  # Most recent entry
                option_type = OptionType.PUT
                most_recent_entry = position.put_entries[-1]
            else:
                self.logger.warning(f"No {leg_type} entries to sell for hedge rebalancing")
                return signals

            # Calculate leg P&L for the rebalancing transaction
            entry_price = most_recent_entry['price']
            current_price = self.data_manager.get_option_price(symbol, strike, position.expiry, leg_type, current_date)

            leg_pnl = 0.0
            if current_price:
                # For LONG hedge positions: P&L = (Current Price - Entry Price) × Quantity × Lot Size
                leg_pnl = (current_price - entry_price) * quantity * position.lot_size
            else:
                self.logger.warning(f"Cannot get current {leg_type} price for P&L calculation")

            # Create SELL signal with P&L information
            signal = TradingSignal(
                symbol=symbol,
                strike=strike,
                expiry=position.expiry,
                option_type=option_type,
                action=SignalAction.SELL,
                quantity=quantity,
                reason=f"Directional hedge rebalance: Sell {leg_type}@{strike} (-{quantity} lots)",
                metadata={
                    "position_type": "directional_hedge_rebalance",
                    "hedge_leg": leg_type,
                    "action": "decrease",
                    "entry_price": entry_price,
                    "exit_price": current_price,
                    "leg_pnl": leg_pnl
                }
            )
            signals.append(signal)

            # Update position quantities (simplified - in practice would need to track which specific entries are closed)
            if leg_type == "call":
                position.call_quantity = max(0, position.call_quantity - quantity)
                if current_price:
                    self.logger.info(f"    └─ SELL {quantity} Call@{strike} | Entry: ₹{entry_price:.2f} → Exit: ₹{current_price:.2f} | Leg P&L: ₹{leg_pnl:,.0f}")
                else:
                    self.logger.info(f"    └─ SELL {quantity} Call@{strike}")
            else:
                position.put_quantity = max(0, position.put_quantity - quantity)
                if current_price:
                    self.logger.info(f"    └─ SELL {quantity} Put@{strike} | Entry: ₹{entry_price:.2f} → Exit: ₹{current_price:.2f} | Leg P&L: ₹{leg_pnl:,.0f}")
                else:
                    self.logger.info(f"    └─ SELL {quantity} Put@{strike}")

        except Exception as e:
            self.logger.error(f"Error creating hedge sell signals for {leg_type}: {e}")

        return signals

    def _create_hedge_exit_signals_by_leg(self, current_date: date, symbol: str, position: PositionState,
                                        leg_type: str) -> List[TradingSignal]:
        """Create exit signals for specific hedge leg when exposure goes to zero."""
        signals = []

        try:
            if leg_type == "call" and position.call_quantity > 0:
                # Exit all call positions with P&L calculation
                total_exit_pnl = 0.0
                for entry in position.call_entries:
                    # Calculate P&L for this specific entry
                    entry_price = entry['price']
                    current_price = self.data_manager.get_option_price(symbol, entry['strike'], position.expiry, "call", current_date)

                    leg_pnl = 0.0
                    if current_price:
                        leg_pnl = (current_price - entry_price) * entry['quantity'] * entry['lot_size']
                        total_exit_pnl += leg_pnl

                    signal = TradingSignal(
                        symbol=symbol,
                        strike=entry['strike'],
                        expiry=position.expiry,
                        option_type=OptionType.CALL,
                        action=SignalAction.SELL,
                        quantity=entry['quantity'],
                        reason=f"Exit CALL hedge: No remaining CALL exposure in portfolio",
                        metadata={
                            "position_type": "directional_hedge_exit",
                            "hedge_leg": "call",
                            "entry_price": entry_price,
                            "exit_price": current_price,
                            "leg_pnl": leg_pnl
                        }
                    )
                    signals.append(signal)

                # Clear call position tracking
                position.call_quantity = 0
                position.call_entries.clear()
                position.call_total_cost_basis = 0.0
                position.call_weighted_avg_price = None
                self.logger.info(f"    └─ EXIT all CALL hedge positions (no CALL exposure) | Total P&L: ₹{total_exit_pnl:,.0f}")

            elif leg_type == "put" and position.put_quantity > 0:
                # Exit all put positions with P&L calculation
                total_exit_pnl = 0.0
                for entry in position.put_entries:
                    # Calculate P&L for this specific entry
                    entry_price = entry['price']
                    current_price = self.data_manager.get_option_price(symbol, entry['strike'], position.expiry, "put", current_date)

                    leg_pnl = 0.0
                    if current_price:
                        leg_pnl = (current_price - entry_price) * entry['quantity'] * entry['lot_size']
                        total_exit_pnl += leg_pnl

                    signal = TradingSignal(
                        symbol=symbol,
                        strike=entry['strike'],
                        expiry=position.expiry,
                        option_type=OptionType.PUT,
                        action=SignalAction.SELL,
                        quantity=entry['quantity'],
                        reason=f"Exit PUT hedge: No remaining PUT exposure in portfolio",
                        metadata={
                            "position_type": "directional_hedge_exit",
                            "hedge_leg": "put",
                            "entry_price": entry_price,
                            "exit_price": current_price,
                            "leg_pnl": leg_pnl
                        }
                    )
                    signals.append(signal)

                # Clear put position tracking
                position.put_quantity = 0
                position.put_entries.clear()
                position.put_total_cost_basis = 0.0
                position.put_weighted_avg_price = None
                self.logger.info(f"    └─ EXIT all PUT hedge positions (no PUT exposure) | Total P&L: ₹{total_exit_pnl:,.0f}")

        except Exception as e:
            self.logger.error(f"Error creating hedge exit signals for {leg_type}: {e}")

        return signals