use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::hint::spin_loop;
use std::thread;
use std::time::Duration;

/// A Lean Left-Right Concurrency Primitive.
/// Allows wait-free reads and a single concurrent writer.
pub struct LeftRight<T> {
    // The two instances of our data: index 0 (Left) and index 1 (Right).
    data: [UnsafeCell<T>; 2],
    
    // The index currently active for readers (0 or 1).
    read_index: AtomicUsize,
    
    // Tracks the number of active readers accessing each index.
    read_counts: [AtomicUsize; 2],
    
    // Serialises writers so only one writer can apply updates at a time.
    write_mutex: Mutex<()>,
}

// Safety: It is safe to share LeftRight across threads if T itself is thread-safe.
unsafe impl<T: Send> Send for LeftRight<T> {}
unsafe impl<T: Sync + Send> Sync for LeftRight<T> {}

impl<T: Clone> LeftRight<T> {
    /// Creates a new LeftRight primitive by cloning the initial data.
    pub fn new(initial: T) -> Self {
        Self {
            data: [UnsafeCell::new(initial.clone()), UnsafeCell::new(initial)],
            read_index: AtomicUsize::new(0),
            read_counts: [AtomicUsize::new(0), AtomicUsize::new(0)],
            write_mutex: Mutex::new(()),
        }
    }

    /// Executes a read operation. 
    /// This is lock-free (practically wait-free) and does not block writers.
    pub fn read<R, F>(&self, f: F) -> R
    where
        F: FnOnce(&T) -> R,
    {
        let mut idx;
        
        // 1. Arrive: Safely register as a reader on the active index.
        loop {
            idx = self.read_index.load(Ordering::Acquire);
            self.read_counts[idx].fetch_add(1, Ordering::SeqCst);
            
            // Double-check that the writer didn't swap the active index 
            // while we were incrementing the counter.
            if self.read_index.load(Ordering::SeqCst) == idx {
                break; // We are safely registered.
            }
            
            // We incremented the inactive counter; back out and retry.
            self.read_counts[idx].fetch_sub(1, Ordering::SeqCst);
        }

        // 2. Read: Access the data safely. The writer is guaranteed not to 
        // mutate this index while our count is > 0.
        let data_ref = unsafe { &*self.data[idx].get() };
        let result = f(data_ref);

        // 3. Depart: Unregister as a reader.
        self.read_counts[idx].fetch_sub(1, Ordering::SeqCst);

        result
    }

    /// Executes a write operation.
    /// The operation is applied to the inactive copy, the pointer is swapped, 
    /// and then the operation is applied to the old active copy.
    pub fn write<F>(&self, mut operation: F)
    where
        F: FnMut(&mut T),
    {
        // Ensure only one writer operates at a time.
        let _guard = self.write_mutex.lock().unwrap();

        let active_idx = self.read_index.load(Ordering::Acquire);
        let inactive_idx = 1 - active_idx;

        // 1. Wait for readers to drain from the currently INACTIVE copy.
        self.wait_for_readers(inactive_idx);

        // 2. Apply the operation to the inactive copy.
        let inactive_data_mut = unsafe { &mut *self.data[inactive_idx].get() };
        operation(inactive_data_mut);

        // 3. Publish the inactive copy, making it the new active copy for future readers.
        self.read_index.store(inactive_idx, Ordering::Release);

        // 4. Wait for readers to drain from the OLD active copy (Grace Period).
        self.wait_for_readers(active_idx);

        // 5. Apply the identical operation to the old active copy to keep them synchronised.
        let active_data_mut = unsafe { &mut *self.data[active_idx].get() };
        operation(active_data_mut);
    }

    /// Spins until there are no active readers on the specified index.
    fn wait_for_readers(&self, idx: usize) {
        while self.read_counts[idx].load(Ordering::Acquire) > 0 {
            spin_loop();
        }
    }
}

fn main() {
    // 1. Initialise the LeftRight primitive with some starting data.
    // We wrap it in an Arc to share ownership across threads.
    let shared_data = Arc::new(LeftRight::new(vec![1, 2, 3]));

    let mut handles = vec![];

    // 2. Spawn a Writer Thread
    let writer_data = Arc::clone(&shared_data);
    let writer_handle = thread::spawn(move || {
        for i in 4..=6 {
            // Simulate some delay between writes
            thread::sleep(Duration::from_millis(50));
            
            println!("Writer is pushing: {}", i);
            writer_data.write(|data| {
                data.push(i);
            });
        }
    });
    handles.push(writer_handle);

    // 3. Spawn Multiple Reader Threads
    for reader_id in 1..=3 {
        let reader_data = Arc::clone(&shared_data);
        let reader_handle = thread::spawn(move || {
            for _ in 0..4 {
                // Perform a wait-free read
                let current_state = reader_data.read(|data| {
                    // We clone the data here just to print it outside the read guard,
                    // but normally you would extract just the specific info you need.
                    data.clone()
                });
                
                println!("Reader {} sees: {:?}", reader_id, current_state);
                
                // Simulate some work before reading again
                thread::sleep(Duration::from_millis(30));
            }
        });
        handles.push(reader_handle);
    }

    // 4. Wait for all threads to finish
    for handle in handles {
        handle.join().unwrap();
    }

    // 5. Verify the final state
    shared_data.read(|data| {
        println!("Final synchronised state: {:?}", data);
    });
}
