from abc import ABC, abstractmethod
from gymnasium import spaces
from typing import Type

import numpy as np

class AbstractResponse(ABC):
    '''Specification for how users interact with recommender'''
    @staticmethod
    @abstractmethod
    def response_space():
        pass 

    @abstractmethod
    def create_observation(self):
        pass

class AbstractUserState(ABC):
    NUM_FEATURES = None

    @abstractmethod
    def create_observation(self):
        pass

    @staticmethod
    @abstractmethod
    def observation_space():
        pass

class AbstractUserSampler(ABC):
    def __init__(
            self, 
            user_ctor: Type[AbstractUserState], 
            seed: int = 42
            ):
        self._user_ctor = user_ctor
        self._seed = seed
        self.reset_sampler()

    def reset_sampler(self):
        self._rng = np.random.default_rng(self._seed)

    @abstractmethod
    def sample_user(self) -> AbstractUserState:
        pass

    def get_user_ctor(self):
        return self._user_ctor
    
class AbstractUserModel(ABC):
    def __init__(
            self,
            response_model_ctor : Type[AbstractResponse],
            user_sampler: AbstractUserSampler, 
            slate_size: int,
                ):
        if not response_model_ctor:
            raise TypeError('Response Model Constructor is a required callable')
        
        self._user_sampler = user_sampler
        self._user_state = self._user_sampler.sample_user()
        self._response_model_ctor = response_model_ctor
        self._slate_size = slate_size

    @abstractmethod
    def update_state(self, slate_documents, responses):
        pass

    def reset(self):
        self._user_state = self._user_sampler.sample_user()

    def reset_sampler(self):
        self._user_sampler.reset_sampler()

    @abstractmethod
    def is_terminal(self) -> bool:
        pass

    def is_truncated(self, step_count: int, max_episode_length: int) -> bool:
        return step_count >= max_episode_length

    def response_space(self):
        res_space = self._response_model_ctor.response_space()
        return spaces.Tuple(
            tuple(
                [res_space] * self._slate_size
            )
        )

    def get_response_model_ctor(self):
        return self._response_model_ctor
    
    def observation_space(self):
        return self._user_state.observation_space()
    
    def create_observation(self):
        return self._user_state.create_observation()
