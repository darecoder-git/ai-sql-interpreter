"""
Stateless service for chart visualization preparation.
Single responsibility: Convert query results to Plotly chart specifications.
"""
from typing import List, Dict, Any, Optional
import pandas as pd


class ChartService:
    """Stateless service for chart visualization."""
    
    @staticmethod
    def prepare_chart(results: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """
        Prepare a Plotly chart specification from query results.
        
        Args:
            results: List of dicts from query execution
            
        Returns:
            Plotly chart dict or None if chart cannot be created
        """
        if not results or len(results) == 0:
            return None
        
        # Convert to DataFrame for easier analysis
        df = pd.DataFrame(results)
        
        if len(df.columns) < 2:
            return None
        
        x_col = df.columns[0]
        y_col = df.columns[1]
        
        # Determine chart type based on column name heuristics
        chart_type = ChartService._infer_chart_type(x_col, df[x_col].dtype)
        
        if chart_type == "line":
            return ChartService._create_line_chart(df, x_col, y_col)
        else:
            return ChartService._create_bar_chart(df, x_col, y_col)
    
    @staticmethod
    def _infer_chart_type(column_name: str, dtype) -> str:
        """Infer appropriate chart type from column name and data type."""
        col_lower = column_name.lower()
        
        # Time-based columns typically use line charts
        if any(term in col_lower for term in ["date", "month", "year", "time"]):
            return "line"
        
        return "bar"
    
    @staticmethod
    def _create_line_chart(
        df: pd.DataFrame,
        x_col: str,
        y_col: str
    ) -> Dict[str, Any]:
        """Create Plotly line chart specification."""
        try:
            import plotly.express as px
            fig = px.line(
                df,
                x=x_col,
                y=y_col,
                title=f"{y_col} over {x_col}"
            )
            return fig.to_dict()
        except Exception as e:
            return None
    
    @staticmethod
    def _create_bar_chart(
        df: pd.DataFrame,
        x_col: str,
        y_col: str
    ) -> Dict[str, Any]:
        """Create Plotly bar chart specification."""
        try:
            import plotly.express as px
            fig = px.bar(
                df,
                x=x_col,
                y=y_col,
                title=f"{y_col} by {x_col}"
            )
            return fig.to_dict()
        except Exception as e:
            return None