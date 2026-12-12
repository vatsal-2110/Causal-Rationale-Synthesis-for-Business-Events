"""
Session-based persistent memory manager for pipeline queries.

This module provides in-memory storage for query plans across multiple
pipeline runs in a single session.
"""

import json
from typing import List, Dict, Any, Optional


class SessionMemory:
    """
    Manages session-based persistent memory for storing and retrieving
    previous query plans.
    
    Usage:
        memory = SessionMemory()
        
        # First query - empty memory
        result1 = run_pipeline(query="query1", state_memory_json=memory.get_state_json())
        memory.add_query_plan(query="query1", plan=result1['module_6_output'])
        
        # Second query - includes previous plan
        result2 = run_pipeline(query="query2", state_memory_json=memory.get_state_json())
        memory.add_query_plan(query="query2", plan=result2['module_6_output'])
    """
    
    def __init__(self):
        """Initialize empty session memory."""
        self._query_history: List[Dict[str, Any]] = []
    
    def add_query_plan(self, query: str, plan: Dict[str, Any]) -> None:
        """
        Add a query and its generated plan to session memory.
        
        Args:
            query: The user query string
            plan: The module_6_output dictionary containing the plan
        """
        entry = {
            "query": query,
            "plan": plan
        }
        self._query_history.append(entry)
    
    def get_state_json(self) -> str:
        """
        Get the state_memory_json string for passing to module 6.
        
        Returns:
            JSON string of query history, or empty string if no history
        """
        if not self._query_history:
            return ""
        
        # Format: List of previous queries with their plans
        # This matches what module 6 expects in state_memory_json
        return json.dumps(self._query_history, indent=2)
    
    def get_history(self) -> List[Dict[str, Any]]:
        """
        Get the full query history as a list.
        
        Returns:
            List of dictionaries containing query and plan
        """
        return self._query_history.copy()
    
    def clear(self) -> None:
        """Clear all session memory."""
        self._query_history = []
    
    def get_last_plan(self) -> Optional[Dict[str, Any]]:
        """
        Get the most recent plan.
        
        Returns:
            The last plan dictionary, or None if no history exists
        """
        if not self._query_history:
            return None
        return self._query_history[-1].get("plan")
    
    def __len__(self) -> int:
        """Return the number of stored query-plan pairs."""
        return len(self._query_history)

