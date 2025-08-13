# Copyright 2024 PRIME team and/or its affiliates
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

from .naive import NaiveRewardManager
from .prime import PrimeRewardManager
from .dapo import DAPORewardManager
from .legal_retrieval import LegalRetrievalRewardManager
from .legal_retrieval_improved import ImprovedLegalRetrievalRewardManager
from .legal_retrieval_improved_v2 import ImprovedLegalRetrievalRewardManagerV2

def get_reward_manager(name: str, **kwargs):
    if name == "naive":
        return NaiveRewardManager(**kwargs)
    elif name == "prime":
        return PrimeRewardManager(**kwargs)
    elif name == "dapo":
        return DAPORewardManager(**kwargs)
    elif name == "legal_retrieval":
        return LegalRetrievalRewardManager(**kwargs)
    elif name == "legal_retrieval_improved":
        return ImprovedLegalRetrievalRewardManager(**kwargs)
    elif name == "legal_retrieval_improved_v2":
        return ImprovedLegalRetrievalRewardManagerV2(**kwargs)
    else:
        raise ValueError(f"Unknown reward manager: {name}")
