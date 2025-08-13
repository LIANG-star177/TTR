# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
from verl.utils.reward_score import RewardScore


class BaseRewardManager(ABC):
    """Base class for reward managers"""
    
    def __init__(self):
        pass
    
    @abstractmethod
    def get_reward_score(
        self,
        prompts: List[str],
        responses: List[str],
        metadata: Optional[List[Dict[str, Any]]] = None
    ) -> List[RewardScore]:
        """
        Calculate reward scores
        
        Args:
            prompts: List of input prompts
            responses: List of model responses
            metadata: Optional metadata
        
        Returns:
            List of RewardScore objects
        """
        pass 