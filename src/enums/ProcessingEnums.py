from enum import Enum

class ProcessingEnums(Enum):
    SESSION_STARTING_STATUS = 'starting'
    SESSION_FAILED_STATUS = 'failed'
    SESSION_STOPPED_STATUS = 'stopped'
    SESSION_RUNNING_STATUS = 'running'