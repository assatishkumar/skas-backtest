"""
Interactive HTML Report Generation for SKAS Backtest Framework

This module provides comprehensive HTML report generation with interactive charts,
position analysis, and performance metrics for the Middle Way strategy backtest.
"""

from .html_generator import HTMLReportGenerator
from .chart_builder import ChartBuilder

__all__ = ['HTMLReportGenerator', 'ChartBuilder']