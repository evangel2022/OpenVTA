// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Lei Meng

//! Single-threaded, strictly FIFO task scheduling for OpenVTA P0.
//!
//! P0 deliberately has no priorities, no preemption, no dynamic device-aware
//! scheduling and no cancellation of running tasks. A task is `Queued` from
//! [`TaskScheduler::submit`] until [`TaskScheduler::pop_next`] hands it to the
//! caller, at which point it becomes `Running`. A running task can only move to
//! `Succeeded` or `Failed`; only queued tasks can be cancelled.
//!
//! The scheduler records every task id it has issued for its whole lifetime;
//! terminal tasks are kept in the state table and are not garbage-collected in
//! P0.

use std::collections::{BTreeMap, VecDeque};
use std::fmt;

/// Opaque task identifier issued by a scheduler. IDs are unique within one
/// scheduler instance and increase monotonically.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TaskId(pub u64);

impl fmt::Display for TaskId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "task-{}", self.0)
    }
}

/// Lifecycle state of a task tracked by the scheduler.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TaskState {
    /// Waiting in the FIFO queue.
    Queued,
    /// Handed out by [`TaskScheduler::pop_next`]; currently being executed.
    Running,
    /// Finished successfully.
    Succeeded,
    /// Finished with an error.
    Failed,
    /// Cancelled while still queued. Running tasks cannot be cancelled in P0.
    Cancelled,
}

impl TaskState {
    /// Returns `true` for terminal states (`Succeeded`, `Failed`, `Cancelled`).
    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Succeeded | Self::Failed | Self::Cancelled)
    }
}

/// A submitted task: its scheduler-assigned id and caller payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Task<T> {
    /// Scheduler-assigned identifier.
    pub id: TaskId,
    /// Caller-provided payload, moved out when the task is popped.
    pub payload: T,
}

/// Errors returned by scheduler state transitions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SchedulerError {
    /// No task with this id has ever been submitted to this scheduler.
    UnknownTask(TaskId),
    /// The task exists, but cannot move from `from` to `to`.
    InvalidTransition {
        /// Task whose transition was rejected.
        id: TaskId,
        /// Current state of the task.
        from: TaskState,
        /// Requested target state.
        to: TaskState,
    },
}

impl fmt::Display for SchedulerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownTask(id) => write!(f, "未知任务：{id}"),
            Self::InvalidTransition { id, from, to } => {
                write!(f, "任务 {id} 不能从 {from:?} 转换到 {to:?}")
            }
        }
    }
}

impl std::error::Error for SchedulerError {}

/// Minimal scheduler abstraction used by the runtime control plane.
///
/// `complete`, `fail` and `cancel` report illegal transitions with
/// [`SchedulerError`] and leave the task state unchanged.
pub trait TaskScheduler<T> {
    /// Enqueues `payload` at the back of the queue and returns its new id.
    fn submit(&mut self, payload: T) -> TaskId;
    /// Pops the oldest queued task and marks it `Running`. Returns `None` when
    /// the queue is empty.
    fn pop_next(&mut self) -> Option<Task<T>>;
    /// Marks a `Running` task as `Succeeded`.
    fn complete(&mut self, id: TaskId) -> Result<(), SchedulerError>;
    /// Marks a `Running` task as `Failed`.
    fn fail(&mut self, id: TaskId) -> Result<(), SchedulerError>;
    /// Marks a `Queued` task as `Cancelled` and removes it from the queue.
    fn cancel(&mut self, id: TaskId) -> Result<(), SchedulerError>;
}

/// Strict FIFO implementation of [`TaskScheduler`].
///
/// `FifoScheduler` is a plain single-threaded data structure and is not
/// synchronized.
#[derive(Debug, Clone)]
pub struct FifoScheduler<T> {
    next_id: u64,
    queue: VecDeque<Task<T>>,
    states: BTreeMap<TaskId, TaskState>,
}

impl<T> FifoScheduler<T> {
    /// Creates an empty scheduler. The first issued id is `TaskId(1)`.
    pub fn new() -> Self {
        Self {
            next_id: 1,
            queue: VecDeque::new(),
            states: BTreeMap::new(),
        }
    }

    /// Returns the current state of `id`, or `None` if the id is unknown.
    pub fn state(&self, id: TaskId) -> Option<TaskState> {
        self.states.get(&id).copied()
    }

    /// Number of tasks currently waiting in the queue (excludes running and
    /// terminal tasks).
    pub fn queued_len(&self) -> usize {
        self.queue.len()
    }

    /// Returns `true` when no task is waiting in the queue.
    pub fn is_empty(&self) -> bool {
        self.queue.is_empty()
    }

    /// Number of tasks ever submitted to this scheduler (including terminal
    /// tasks, which remain in the state table).
    pub fn known_len(&self) -> usize {
        self.states.len()
    }

    /// Cancels every queued task in FIFO order and returns their ids.
    ///
    /// Tasks that are already running or terminal are left untouched, so a
    /// runtime shutdown can use this to drain the queue without touching the
    /// (single) task that may be executing. Payloads of cancelled tasks are
    /// dropped.
    pub fn cancel_queued(&mut self) -> Vec<TaskId> {
        let mut cancelled = Vec::with_capacity(self.queue.len());
        while let Some(task) = self.queue.pop_front() {
            self.states.insert(task.id, TaskState::Cancelled);
            cancelled.push(task.id);
        }
        cancelled
    }

    fn transition_running(&mut self, id: TaskId, to: TaskState) -> Result<(), SchedulerError> {
        match self.states.get(&id).copied() {
            Some(TaskState::Running) => {
                self.states.insert(id, to);
                Ok(())
            }
            Some(from) => Err(SchedulerError::InvalidTransition { id, from, to }),
            None => Err(SchedulerError::UnknownTask(id)),
        }
    }
}

impl<T> Default for FifoScheduler<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> TaskScheduler<T> for FifoScheduler<T> {
    fn submit(&mut self, payload: T) -> TaskId {
        let id = TaskId(self.next_id);
        // `u64::MAX` tasks cannot realistically be submitted in P0; fail loudly
        // rather than silently wrapping ids and reusing a task id.
        self.next_id = self
            .next_id
            .checked_add(1)
            .expect("任务 ID 空间耗尽（u64 溢出）");
        self.queue.push_back(Task { id, payload });
        self.states.insert(id, TaskState::Queued);
        id
    }

    fn pop_next(&mut self) -> Option<Task<T>> {
        let task = self.queue.pop_front()?;
        self.states.insert(task.id, TaskState::Running);
        Some(task)
    }

    fn complete(&mut self, id: TaskId) -> Result<(), SchedulerError> {
        self.transition_running(id, TaskState::Succeeded)
    }

    fn fail(&mut self, id: TaskId) -> Result<(), SchedulerError> {
        self.transition_running(id, TaskState::Failed)
    }

    fn cancel(&mut self, id: TaskId) -> Result<(), SchedulerError> {
        match self.states.get(&id).copied() {
            Some(TaskState::Queued) => {
                let Some(position) = self.queue.iter().position(|task| task.id == id) else {
                    // Cannot happen while the queue and state table are kept in
                    // sync; report as unknown rather than panicking.
                    return Err(SchedulerError::UnknownTask(id));
                };
                self.queue.remove(position);
                self.states.insert(id, TaskState::Cancelled);
                Ok(())
            }
            Some(from) => Err(SchedulerError::InvalidTransition {
                id,
                from,
                to: TaskState::Cancelled,
            }),
            None => Err(SchedulerError::UnknownTask(id)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scheduler() -> FifoScheduler<&'static str> {
        FifoScheduler::new()
    }

    #[test]
    fn new_scheduler_is_empty() {
        let scheduler = scheduler();
        assert_eq!(scheduler.queued_len(), 0);
        assert_eq!(scheduler.known_len(), 0);
        assert!(scheduler.is_empty());
        assert_eq!(scheduler.state(TaskId(1)), None);
    }

    #[test]
    fn default_and_new_are_equivalent() {
        let mut scheduler: FifoScheduler<u32> = FifoScheduler::default();
        let id = scheduler.submit(7);
        assert_eq!(scheduler.state(id), Some(TaskState::Queued));
    }

    #[test]
    fn ids_start_at_one_and_increase_monotonically() {
        let mut scheduler = scheduler();
        let first = scheduler.submit("a");
        let second = scheduler.submit("b");
        let third = scheduler.submit("c");
        assert_eq!(first, TaskId(1));
        assert_eq!(second, TaskId(2));
        assert_eq!(third, TaskId(3));
        assert!(first < second && second < third);
        assert_eq!(scheduler.known_len(), 3);
    }

    #[test]
    fn pop_next_returns_tasks_in_strict_fifo_order() {
        let mut scheduler = scheduler();
        let a = scheduler.submit("a");
        let b = scheduler.submit("b");
        let c = scheduler.submit("c");

        assert_eq!(scheduler.queued_len(), 3);
        let first = scheduler.pop_next().expect("first task");
        assert_eq!(first.id, a);
        assert_eq!(first.payload, "a");
        assert_eq!(scheduler.state(a), Some(TaskState::Running));
        assert_eq!(scheduler.queued_len(), 2);

        let second = scheduler.pop_next().expect("second task");
        assert_eq!(second.id, b);
        assert_eq!(second.payload, "b");

        let third = scheduler.pop_next().expect("third task");
        assert_eq!(third.id, c);
        assert_eq!(third.payload, "c");

        assert!(scheduler.pop_next().is_none());
        assert!(scheduler.is_empty());
        assert_eq!(scheduler.queued_len(), 0);
    }

    #[test]
    fn pop_next_on_empty_scheduler_returns_none() {
        let mut scheduler = scheduler();
        assert!(scheduler.pop_next().is_none());
        assert!(scheduler.pop_next().is_none());
    }

    #[test]
    fn complete_moves_running_task_to_succeeded() {
        let mut scheduler = scheduler();
        let id = scheduler.submit("job");
        assert!(
            scheduler.complete(id).is_err(),
            "queued task is not running"
        );

        let _ = scheduler.pop_next();
        assert_eq!(scheduler.complete(id), Ok(()));
        assert_eq!(scheduler.state(id), Some(TaskState::Succeeded));
        assert!(TaskState::Succeeded.is_terminal());
    }

    #[test]
    fn fail_moves_running_task_to_failed() {
        let mut scheduler = scheduler();
        let id = scheduler.submit("job");
        let _ = scheduler.pop_next();
        assert_eq!(scheduler.fail(id), Ok(()));
        assert_eq!(scheduler.state(id), Some(TaskState::Failed));
        assert!(TaskState::Failed.is_terminal());
    }

    #[test]
    fn completing_unknown_task_reports_unknown_task() {
        let mut scheduler = scheduler();
        assert_eq!(
            scheduler.complete(TaskId(99)),
            Err(SchedulerError::UnknownTask(TaskId(99)))
        );
        assert_eq!(
            scheduler.fail(TaskId(99)),
            Err(SchedulerError::UnknownTask(TaskId(99)))
        );
        assert_eq!(
            scheduler.cancel(TaskId(99)),
            Err(SchedulerError::UnknownTask(TaskId(99)))
        );
    }

    #[test]
    fn completing_a_queued_task_is_an_invalid_transition() {
        let mut scheduler = scheduler();
        let id = scheduler.submit("job");
        assert_eq!(
            scheduler.complete(id),
            Err(SchedulerError::InvalidTransition {
                id,
                from: TaskState::Queued,
                to: TaskState::Succeeded,
            })
        );
        assert_eq!(scheduler.state(id), Some(TaskState::Queued));
        assert_eq!(scheduler.queued_len(), 1);
        // The rejected transition did not disturb the queue.
        assert_eq!(scheduler.pop_next().map(|task| task.id), Some(id));
    }

    #[test]
    fn failing_a_queued_task_is_an_invalid_transition() {
        let mut scheduler = scheduler();
        let id = scheduler.submit("job");
        assert_eq!(
            scheduler.fail(id),
            Err(SchedulerError::InvalidTransition {
                id,
                from: TaskState::Queued,
                to: TaskState::Failed,
            })
        );
        assert_eq!(scheduler.state(id), Some(TaskState::Queued));
    }

    #[test]
    fn terminal_tasks_cannot_transition_again() {
        let mut scheduler = scheduler();
        let ok = scheduler.submit("ok");
        let bad = scheduler.submit("bad");
        let _ = scheduler.pop_next();
        let _ = scheduler.pop_next();
        assert_eq!(scheduler.complete(ok), Ok(()));
        assert_eq!(scheduler.fail(bad), Ok(()));

        assert_eq!(
            scheduler.complete(ok),
            Err(SchedulerError::InvalidTransition {
                id: ok,
                from: TaskState::Succeeded,
                to: TaskState::Succeeded,
            })
        );
        assert_eq!(
            scheduler.fail(ok),
            Err(SchedulerError::InvalidTransition {
                id: ok,
                from: TaskState::Succeeded,
                to: TaskState::Failed,
            })
        );
        assert_eq!(
            scheduler.complete(bad),
            Err(SchedulerError::InvalidTransition {
                id: bad,
                from: TaskState::Failed,
                to: TaskState::Succeeded,
            })
        );
        assert_eq!(
            scheduler.cancel(ok),
            Err(SchedulerError::InvalidTransition {
                id: ok,
                from: TaskState::Succeeded,
                to: TaskState::Cancelled,
            })
        );
        assert_eq!(
            scheduler.cancel(bad),
            Err(SchedulerError::InvalidTransition {
                id: bad,
                from: TaskState::Failed,
                to: TaskState::Cancelled,
            })
        );
    }

    #[test]
    fn cancel_only_works_on_queued_tasks() {
        let mut scheduler = scheduler();
        let queued = scheduler.submit("queued");
        let running = scheduler.submit("running");
        let done = scheduler.submit("done");

        // `running` is at the head of the queue; pop it.
        assert_eq!(scheduler.pop_next().map(|task| task.id), Some(queued));
        assert_eq!(scheduler.complete(queued), Ok(()));
        assert_eq!(scheduler.pop_next().map(|task| task.id), Some(running));

        // `done` is still queued.
        assert_eq!(scheduler.cancel(done), Ok(()));
        assert_eq!(scheduler.state(done), Some(TaskState::Cancelled));
        assert_eq!(scheduler.queued_len(), 0);
        assert!(scheduler.pop_next().is_none());

        // Running tasks cannot be cancelled in P0.
        assert_eq!(
            scheduler.cancel(running),
            Err(SchedulerError::InvalidTransition {
                id: running,
                from: TaskState::Running,
                to: TaskState::Cancelled,
            })
        );
        assert_eq!(scheduler.state(running), Some(TaskState::Running));
        // The running task can still finish.
        assert_eq!(scheduler.complete(running), Ok(()));
    }

    #[test]
    fn cancelling_a_queued_task_removes_it_and_keeps_relative_order() {
        let mut scheduler = scheduler();
        let a = scheduler.submit("a");
        let b = scheduler.submit("b");
        let c = scheduler.submit("c");
        let d = scheduler.submit("d");

        assert_eq!(scheduler.cancel(b), Ok(()));
        assert_eq!(scheduler.state(b), Some(TaskState::Cancelled));
        assert_eq!(scheduler.queued_len(), 3);
        // Cancelling twice is an invalid transition, not a second success.
        assert_eq!(
            scheduler.cancel(b),
            Err(SchedulerError::InvalidTransition {
                id: b,
                from: TaskState::Cancelled,
                to: TaskState::Cancelled,
            })
        );

        let popped: Vec<TaskId> = std::iter::from_fn(|| scheduler.pop_next())
            .map(|task| task.id)
            .collect();
        assert_eq!(popped, vec![a, c, d]);
    }

    #[test]
    fn cancel_queued_cancels_every_queued_task_in_fifo_order() {
        let mut scheduler = scheduler();
        let a = scheduler.submit("a");
        let b = scheduler.submit("b");
        let c = scheduler.submit("c");
        let d = scheduler.submit("d");

        // a is running, b is cancelled explicitly, c/d stay queued.
        let _ = scheduler.pop_next();
        assert_eq!(scheduler.cancel(b), Ok(()));

        let cancelled = scheduler.cancel_queued();
        assert_eq!(cancelled, vec![c, d]);
        assert_eq!(scheduler.state(a), Some(TaskState::Running));
        assert_eq!(scheduler.state(b), Some(TaskState::Cancelled));
        assert_eq!(scheduler.state(c), Some(TaskState::Cancelled));
        assert_eq!(scheduler.state(d), Some(TaskState::Cancelled));
        assert_eq!(scheduler.queued_len(), 0);
        assert!(scheduler.pop_next().is_none());
        // The running task is untouched and can still finish.
        assert_eq!(scheduler.complete(a), Ok(()));
        // Cancelling an empty queue is a no-op.
        assert!(scheduler.cancel_queued().is_empty());
    }

    #[test]
    fn cancel_queued_on_an_empty_scheduler_returns_no_ids() {
        let mut scheduler = scheduler();
        assert!(scheduler.cancel_queued().is_empty());
        assert!(scheduler.is_empty());
        assert_eq!(scheduler.known_len(), 0);
    }

    #[test]
    fn queue_depth_is_reported_independently_of_terminal_history() {
        let mut scheduler: FifoScheduler<u32> = FifoScheduler::new();
        let a = scheduler.submit(1_u32);
        let b = scheduler.submit(2_u32);
        assert_eq!(scheduler.queued_len(), 2);
        let _ = scheduler.pop_next();
        assert_eq!(scheduler.queued_len(), 1);
        assert_eq!(scheduler.complete(a), Ok(()));
        assert_eq!(scheduler.queued_len(), 1);
        assert_eq!(scheduler.known_len(), 2);
        let _ = scheduler.pop_next();
        assert_eq!(scheduler.fail(b), Ok(()));
        assert_eq!(scheduler.queued_len(), 0);
        assert_eq!(scheduler.known_len(), 2);
    }

    #[test]
    fn payloads_are_moved_out_of_the_scheduler() {
        let mut scheduler: FifoScheduler<String> = FifoScheduler::new();
        let id = scheduler.submit("payload".to_owned());
        let task = scheduler.pop_next().expect("task must be queued");
        assert_eq!(task.id, id);
        assert_eq!(task.payload, "payload");
    }

    #[test]
    fn trait_object_is_usable() {
        let mut scheduler: Box<dyn TaskScheduler<u32>> = Box::new(FifoScheduler::new());
        let a = scheduler.submit(10);
        let b = scheduler.submit(20);
        assert_eq!(scheduler.pop_next().map(|task| task.payload), Some(10));
        assert_eq!(scheduler.complete(a), Ok(()));
        assert_eq!(scheduler.cancel(b), Ok(()));
        assert!(scheduler.pop_next().is_none());
    }

    #[test]
    fn errors_implement_display_and_std_error() {
        let errors = [
            SchedulerError::UnknownTask(TaskId(4)),
            SchedulerError::InvalidTransition {
                id: TaskId(5),
                from: TaskState::Running,
                to: TaskState::Cancelled,
            },
        ];
        for error in errors {
            let message = error.to_string();
            assert!(!message.is_empty());
            let as_std_error: &dyn std::error::Error = &error;
            assert_eq!(as_std_error.to_string(), message);
        }
        assert_eq!(TaskId(7).to_string(), "task-7");
    }

    #[test]
    fn task_state_terminal_classification() {
        assert!(!TaskState::Queued.is_terminal());
        assert!(!TaskState::Running.is_terminal());
        assert!(TaskState::Succeeded.is_terminal());
        assert!(TaskState::Failed.is_terminal());
        assert!(TaskState::Cancelled.is_terminal());
    }
}
