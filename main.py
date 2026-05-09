# Tomato Leaf Disease Detection System
# A lightweight ML model with GUI for offline mobile deployment

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, f1_score, recall_score, precision_score
import cv2
import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk
import threading
import time

class TomatoDiseaseDetector:
    def __init__(self):
        self.model = None
        self.class_names = [
            'Bacterial_spot', 'Early_blight', 'Late_blight', 'Leaf_Mold',
            'Septoria_leaf_spot', 'Spider_mites_Two_spotted_spider_mite',
            'Target_Spot', 'Tomato_Yellow_Leaf_Curl_Virus',
            'Tomato_mosaic_virus', 'healthy'
        ]
        self.img_size = (224, 224)
        self.batch_size = 32
        
    def create_lightweight_model(self, num_classes=None):
        """Create a lightweight model based on MobileNetV2 for mobile deployment"""
        # Use actual number of classes from data if provided
        if num_classes is None:
            num_classes = len(self.class_names)
        
        # Use MobileNetV2 as base (lightweight architecture)
        base_model = MobileNetV2(
            input_shape=(224, 224, 3),
            include_top=False,
            weights='imagenet',
            alpha=0.75  # Reduce width multiplier for even lighter model
        )
        
        # Freeze base model layers
        base_model.trainable = False
        
        # Add custom classification head
        model = models.Sequential([
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.Dropout(0.3),
            layers.Dense(128, activation='relu'),
            layers.Dropout(0.2),
            layers.Dense(num_classes, activation='softmax')  # Use dynamic num_classes
        ])
        
        # Compile with optimizer suitable for fine-tuning
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        return model
    
    def prepare_data_generators(self, train_dir, val_dir, test_dir):
        """Prepare data generators with augmentation"""
        # Data augmentation for training
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=30,
            width_shift_range=0.2,
            height_shift_range=0.2,
            shear_range=0.2,
            zoom_range=0.2,
            horizontal_flip=True,
            fill_mode='nearest'
        )
        
        # Only rescaling for validation and test
        val_test_datagen = ImageDataGenerator(rescale=1./255)
        
        train_generator = train_datagen.flow_from_directory(
            train_dir,
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='categorical',
            shuffle=True
        )
        
        val_generator = val_test_datagen.flow_from_directory(
            val_dir,
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='categorical',
            shuffle=False
        )
        
        test_generator = val_test_datagen.flow_from_directory(
            test_dir,
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='categorical',
            shuffle=False
        )
        
        return train_generator, val_generator, test_generator
    
    def train_model(self, train_generator, val_generator, epochs=20):
        """Train the model with callbacks for optimization"""
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_accuracy',
                patience=5,
                restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.2,
                patience=3,
                min_lr=1e-7
            ),
            keras.callbacks.ModelCheckpoint(
                'best_tomato_model.h5',
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            )
        ]
        
        history = self.model.fit(
            train_generator,
            epochs=epochs,
            validation_data=val_generator,
            callbacks=callbacks,
            verbose=1
        )
        
        return history
    
    def fine_tune_model(self, train_generator, val_generator, epochs=10):
        """Fine-tune the model by unfreezing some layers"""
        # Unfreeze the top layers of the base model
        self.model.layers[0].trainable = True
        
        # Fine-tune from this layer onwards
        fine_tune_at = 100
        
        # Freeze all the layers before fine_tune_at
        for layer in self.model.layers[0].layers[:fine_tune_at]:
            layer.trainable = False
        
        # Use a lower learning rate for fine-tuning
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.0001/10),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        history_fine = self.model.fit(
            train_generator,
            epochs=epochs,
            validation_data=val_generator,
            verbose=1
        )
        
        return history_fine
    
    def evaluate_model(self, test_generator):
        """Comprehensive model evaluation"""
        # Get predictions
        test_generator.reset()
        predictions = self.model.predict(test_generator, verbose=1)
        predicted_classes = np.argmax(predictions, axis=1)
        
        # Get true labels
        true_classes = test_generator.classes
        class_labels = list(test_generator.class_indices.keys())
        
        # Calculate metrics
        accuracy = np.mean(predicted_classes == true_classes)
        f1 = f1_score(true_classes, predicted_classes, average='weighted')
        recall = recall_score(true_classes, predicted_classes, average='weighted')
        precision = precision_score(true_classes, predicted_classes, average='weighted')
        
        print(f"Overall Accuracy: {accuracy:.4f}")
        print(f"F1-Score (weighted): {f1:.4f}")
        print(f"Recall (weighted): {recall:.4f}")
        print(f"Precision (weighted): {precision:.4f}")
        
        # Classification report
        print("\nDetailed Classification Report:")
        print(classification_report(true_classes, predicted_classes, 
                                  target_names=class_labels))
        
        # Confusion Matrix
        cm = confusion_matrix(true_classes, predicted_classes)
        plt.figure(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=class_labels, yticklabels=class_labels)
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.show()
        
        return {
            'accuracy': accuracy,
            'f1_score': f1,
            'recall': recall,
            'precision': precision,
            'confusion_matrix': cm
        }
    
    def optimize_for_mobile(self):
        """Optimize model for mobile deployment"""
        # Convert to TensorFlow Lite
        converter = tf.lite.TFLiteConverter.from_keras_model(self.model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        
        # Optional: Use float16 quantization for smaller size
        converter.target_spec.supported_types = [tf.float16]
        
        tflite_model = converter.convert()
        
        # Save the model
        with open('tomato_disease_model.tflite', 'wb') as f:
            f.write(tflite_model)
        
        print(f"Model size: {len(tflite_model) / 1024 / 1024:.2f} MB")
        return tflite_model
    
    def preprocess_image(self, image_path):
        """Preprocess image for prediction"""
        img = cv2.imread(image_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, self.img_size)
        img = img.astype(np.float32) / 255.0
        img = np.expand_dims(img, axis=0)
        return img
    
    def predict_disease(self, image_path):
        """Predict disease from image"""
        if self.model is None:
            raise ValueError("Model not loaded. Please train or load a model first.")
        
        start_time = time.time()
        img = self.preprocess_image(image_path)
        predictions = self.model.predict(img, verbose=0)
        inference_time = time.time() - start_time
        
        predicted_class_idx = np.argmax(predictions[0])
        confidence = predictions[0][predicted_class_idx]
        
        # Ensure we don't go out of bounds
        if predicted_class_idx < len(self.class_names):
            predicted_class = self.class_names[predicted_class_idx]
        else:
            predicted_class = f"Unknown_class_{predicted_class_idx}"
        
        return predicted_class, confidence, inference_time
    
    def save_model(self, filepath='tomato_disease_model.h5'):
        """Save the trained model"""
        if self.model:
            self.model.save(filepath)
            print(f"Model saved to {filepath}")
    
    def load_model(self, filepath='tomato_disease_model.h5'):
        """Load a trained model"""
        self.model = keras.models.load_model(filepath)
        print(f"Model loaded from {filepath}")

class TomatoDiseaseGUI:
    def __init__(self):
        self.detector = TomatoDiseaseDetector()
        self.model_loaded = False
        self.current_image_path = None
        
        # Initialize Tkinter root
        try:
            self.root = tk.Tk()
            self.root.title("Tomato Leaf Disease Detector")
            self.root.geometry("800x600")
            self.root.configure(bg='#f0f0f0')
            
            # Setup GUI first
            self.setup_gui()
            
            # Then try to load models (this might take time)
            self.root.after(100, self._try_load_models_async)
            
        except Exception as e:
            print(f"Error initializing GUI: {e}")
            if hasattr(self, 'root'):
                self.root.destroy()
            raise
    
    def _try_load_models_async(self):
        """Try to load model asynchronously after GUI is ready"""
        try:
            self.status_label.config(text="Loading models...", fg='#f39c12')
            self.root.update()
            
            # Try to load models in a separate thread to avoid blocking GUI
            thread = threading.Thread(target=self._try_load_models_thread)
            thread.daemon = True
            thread.start()
            
        except Exception as e:
            print(f"Error in async model loading: {e}")
            self.status_label.config(text="Error loading models", fg='#e74c3c')
    
    def _try_load_models_thread(self):
        """Model loading thread"""
        try:
            self._try_load_models()
            # Update GUI in main thread
            if self.model_loaded:
                self.root.after(0, lambda: self.status_label.config(text="Model Loaded ✓", fg='#27ae60'))
            else:
                self.root.after(0, lambda: self.status_label.config(text="No Model - Click 'Create Demo Model' below", fg='#e74c3c'))
        except Exception as e:
            print(f"Error in model loading thread: {e}")
            self.root.after(0, lambda: self.status_label.config(text="Error loading models", fg='#e74c3c'))
    
    def _try_load_models(self):
        """Try to load model from multiple possible locations"""
        model_paths = [
            'tomato_disease_model.h5',
            'best_tomato_model.h5',
            'trained_tomato_model.h5',
            'model.h5'
        ]
        
        for model_path in model_paths:
            try:
                if os.path.exists(model_path):
                    self.detector.load_model(model_path)
                    self.model_loaded = True
                    print(f"Model loaded from: {model_path}")
                    return
            except Exception as e:
                print(f"Failed to load {model_path}: {e}")
                continue
        
        # Check if training data exists but don't auto-train (too time consuming)
        if os.path.exists('train') and os.path.isdir('train'):
            print("Training data found! Use 'Train with Real Data' button to train a model.")
        else:
            print("No pre-trained model or training data found.")
        
        self.model_loaded = False
    
    def _auto_train_with_data(self):
        """Automatically train model with local training data"""
        try:
            print("Starting automatic training with your dataset...")
            
            # Check training data structure
            train_path = 'train'
            classes = [d for d in os.listdir(train_path) 
                      if os.path.isdir(os.path.join(train_path, d))]
            
            print(f"Found {len(classes)} disease classes: {classes}")
            
            # Update class names based on actual data
            self.detector.class_names = sorted(classes)
            
            # Create the model with correct number of classes
            self.detector.create_lightweight_model(num_classes=len(classes))
            
            # Split training data into train/validation
            self._prepare_train_val_split()
            
            # Train the model
            self._train_with_real_data()
            
            self.model_loaded = True
            print("Model training completed successfully!")
            
        except Exception as e:
            print(f"Error during auto-training: {e}")
            self._create_demo_model()
    
    def _prepare_train_val_split(self):
        """Prepare training and validation split from train folder"""
        import shutil
        from sklearn.model_selection import train_test_split
        
        train_path = 'train'
        temp_train_path = 'temp_train'
        temp_val_path = 'temp_val'
        
        # Create temporary directories
        os.makedirs(temp_train_path, exist_ok=True)
        os.makedirs(temp_val_path, exist_ok=True)
        
        # Split data for each class
        for class_name in self.detector.class_names:
            class_path = os.path.join(train_path, class_name)
            if not os.path.exists(class_path):
                continue
                
            # Get all images in this class
            images = [f for f in os.listdir(class_path) 
                     if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
            
            if len(images) == 0:
                continue
            
            # Split 80-20 for train-validation
            train_imgs, val_imgs = train_test_split(
                images, test_size=0.2, random_state=42
            )
            
            # Create class directories
            os.makedirs(os.path.join(temp_train_path, class_name), exist_ok=True)
            os.makedirs(os.path.join(temp_val_path, class_name), exist_ok=True)
            
            # Copy files to respective directories
            for img in train_imgs:
                src = os.path.join(class_path, img)
                dst = os.path.join(temp_train_path, class_name, img)
                shutil.copy2(src, dst)
            
            for img in val_imgs:
                src = os.path.join(class_path, img)
                dst = os.path.join(temp_val_path, class_name, img)
                shutil.copy2(src, dst)
            
            print(f"Class {class_name}: {len(train_imgs)} train, {len(val_imgs)} val images")
    
    def _train_with_real_data(self):
        """Train model with real data"""
        try:
            # Prepare data generators
            train_gen, val_gen, _ = self.detector.prepare_data_generators(
                'temp_train', 'temp_val', 'temp_val'  # Using val as test for now
            )
            
            print("Starting model training...")
            print("This may take 15-30 minutes depending on your hardware...")
            
            # Train with callbacks for better performance
            callbacks = [
                keras.callbacks.EarlyStopping(
                    monitor='val_accuracy',
                    patience=8,
                    restore_best_weights=True,
                    verbose=1
                ),
                keras.callbacks.ReduceLROnPlateau(
                    monitor='val_loss',
                    factor=0.3,
                    patience=4,
                    min_lr=1e-7,
                    verbose=1
                ),
                keras.callbacks.ModelCheckpoint(
                    'best_tomato_model.h5',
                    monitor='val_accuracy',
                    save_best_only=True,
                    verbose=1
                )
            ]
            
            # Initial training
            history = self.detector.model.fit(
                train_gen,
                epochs=25,
                validation_data=val_gen,
                callbacks=callbacks,
                verbose=1
            )
            
            # Fine-tuning phase
            print("Starting fine-tuning phase...")
            self.detector.fine_tune_model(train_gen, val_gen, epochs=10)
            
            # Save final model
            self.detector.save_model('trained_tomato_model.h5')
            
            # Evaluate model
            print("Evaluating model performance...")
            metrics = self.detector.evaluate_model(val_gen)
            
            # Clean up temporary directories
            self._cleanup_temp_dirs()
            
            print(f"Training completed! Final accuracy: {metrics['accuracy']:.3f}")
            
        except Exception as e:
            print(f"Error during training: {e}")
            self._cleanup_temp_dirs()
            raise e
    
    def _cleanup_temp_dirs(self):
        """Clean up temporary directories"""
        import shutil
        for temp_dir in ['temp_train', 'temp_val']:
            if os.path.exists(temp_dir):
                shutil.rmtree(temp_dir)
                print(f"Cleaned up {temp_dir}")
    
    def _create_demo_model(self):
        """Create a lightweight demo model for testing purposes"""
        try:
            print("Creating demo model architecture...")
            self.detector.create_lightweight_model()
            
            # Initialize with random weights (for demo purposes)
            # In production, you would train this model with real data
            print("Demo model created successfully!")
            print("Note: This is a demo model with random weights.")
            print("For production use, please train the model with your dataset.")
            
            self.model_loaded = True
            
        except Exception as e:
            print(f"Error creating demo model: {e}")
            self.model_loaded = False
    
    def _download_pretrained_model(self):
        """Create a simple trained model for demonstration"""
        try:
            # Create the model
            self.detector.create_lightweight_model()
            
            # Create some dummy training data for demonstration
            dummy_x = np.random.random((100, 224, 224, 3))
            dummy_y = keras.utils.to_categorical(np.random.randint(0, len(self.detector.class_names), 100), len(self.detector.class_names))
            
            print("Training demo model with sample data...")
            print("This may take a few minutes...")
            
            # Quick training on dummy data (just for demo)
            self.detector.model.fit(dummy_x, dummy_y, epochs=1, verbose=1)
            
            # Save the model
            self.detector.save_model('demo_tomato_model.h5')
            print("Demo model trained and saved!")
            
            self.model_loaded = True
            if hasattr(self, 'status_label'):
                self.status_label.config(
                    text="Demo Model Loaded ✓",
                    fg='#f39c12'  # Orange color to indicate it's a demo
                )
            
        except Exception as e:
            print(f"Error creating trained demo model: {e}")
            if hasattr(self, 'root'):
                messagebox.showerror("Error", f"Could not create demo model: {str(e)}")
    
    def setup_gui(self):
        """Setup the graphical user interface"""
        try:
            # Title
            title_label = tk.Label(
                self.root, 
                text="🍅 Tomato Leaf Disease Detector", 
                font=("Arial", 20, "bold"),
                bg='#f0f0f0',
                fg='#2c3e50'
            )
            title_label.pack(pady=20)
            
            # Model status with better feedback - Initialize as loading
            self.status_label = tk.Label(
                self.root,
                text="Initializing...",
                font=("Arial", 12),
                bg='#f0f0f0',
                fg='#f39c12'
            )
            self.status_label.pack(pady=5)
            
            # Main frame
            main_frame = tk.Frame(self.root, bg='#f0f0f0')
            main_frame.pack(expand=True, fill='both', padx=20, pady=20)
            
            # Left frame for image
            left_frame = tk.Frame(main_frame, bg='#ffffff', relief='raised', bd=2)
            left_frame.pack(side='left', fill='both', expand=True, padx=(0, 10))
            
            self.image_label = tk.Label(
                left_frame,
                text="No Image Selected\n\nClick 'Upload Image' to start",
                font=("Arial", 14),
                bg='#ffffff',
                fg='#7f8c8d',
                justify='center'
            )
            self.image_label.pack(expand=True, fill='both', padx=20, pady=20)
            
            # Right frame for controls and results
            right_frame = tk.Frame(main_frame, bg='#f0f0f0')
            right_frame.pack(side='right', fill='y', padx=(10, 0))
            
            # Upload button
            self.upload_btn = tk.Button(
                right_frame,
                text="📁 Upload Image",
                font=("Arial", 12, "bold"),
                bg='#3498db',
                fg='white',
                padx=20,
                pady=10,
                command=self.upload_image,
                cursor='hand2'
            )
            self.upload_btn.pack(pady=10, fill='x')
            
            # Predict button
            self.predict_btn = tk.Button(
                right_frame,
                text="🔍 Analyze Disease",
                font=("Arial", 12, "bold"),
                bg='#e67e22',
                fg='white',
                padx=20,
                pady=10,
                command=self.predict_disease,
                cursor='hand2',
                state='disabled'
            )
            self.predict_btn.pack(pady=10, fill='x')
            
            # Results frame
            results_frame = tk.LabelFrame(
                right_frame,
                text="Analysis Results",
                font=("Arial", 12, "bold"),
                bg='#f0f0f0',
                fg='#2c3e50'
            )
            results_frame.pack(pady=20, fill='both', expand=True)
            
            # Disease result
            self.disease_label = tk.Label(
                results_frame,
                text="Disease: Not analyzed",
                font=("Arial", 11),
                bg='#f0f0f0',
                fg='#2c3e50',
                wraplength=200,
                justify='left'
            )
            self.disease_label.pack(anchor='w', padx=10, pady=5)
            
            # Confidence result
            self.confidence_label = tk.Label(
                results_frame,
                text="Confidence: N/A",
                font=("Arial", 11),
                bg='#f0f0f0',
                fg='#2c3e50'
            )
            self.confidence_label.pack(anchor='w', padx=10, pady=5)
            
            # Inference time
            self.time_label = tk.Label(
                results_frame,
                text="Processing Time: N/A",
                font=("Arial", 11),
                bg='#f0f0f0',
                fg='#2c3e50'
            )
            self.time_label.pack(anchor='w', padx=10, pady=5)
            
            # Progress bar
            self.progress = ttk.Progressbar(
                results_frame,
                mode='indeterminate'
            )
            self.progress.pack(fill='x', padx=10, pady=10)
            
            # Train with real data button
            self.train_btn = tk.Button(
                right_frame,
                text="🎯 Train with Real Data",
                font=("Arial", 10, "bold"),
                bg='#27ae60',
                fg='white',
                padx=10,
                pady=8,
                command=self.train_with_data,
                cursor='hand2'
            )
            self.train_btn.pack(pady=3, fill='x')
            
            # Load model button
            self.load_model_btn = tk.Button(
                right_frame,
                text="📁 Load Model File",
                font=("Arial", 10),
                bg='#95a5a6',
                fg='white',
                padx=10,
                pady=5,
                command=self.load_model,
                cursor='hand2'
            )
            self.load_model_btn.pack(pady=2, fill='x')
            
            # Create demo model button
            self.demo_model_btn = tk.Button(
                right_frame,
                text="🔧 Create Demo Model",
                font=("Arial", 10),
                bg='#f39c12',
                fg='white',
                padx=10,
                pady=5,
                command=self.create_demo_model,
                cursor='hand2'
            )
            self.demo_model_btn.pack(pady=2, fill='x')
            
            # Training progress frame
            self.training_frame = tk.LabelFrame(
                right_frame,
                text="Training Progress",
                font=("Arial", 10, "bold"),
                bg='#f0f0f0',
                fg='#2c3e50'
            )
            self.training_frame.pack(pady=5, fill='x')
            
            # Training status
            self.training_status = tk.Label(
                self.training_frame,
                text="Ready to train",
                font=("Arial", 9),
                bg='#f0f0f0',
                fg='#7f8c8d'
            )
            self.training_status.pack(padx=5, pady=2)
            
            # Training progress bar
            self.training_progress = ttk.Progressbar(
                self.training_frame,
                mode='determinate'
            )
            self.training_progress.pack(fill='x', padx=10, pady=5)
            
            print("GUI setup completed successfully!")
            
        except Exception as e:
            print(f"Error setting up GUI: {e}")
            raise
    
    def train_with_data(self):
        """Train model with real data"""
        # Check if train folder exists
        if not os.path.exists('train') or not os.path.isdir('train'):
            messagebox.showerror(
                "Training Data Not Found",
                "Could not find 'train' folder in the current directory.\n\n"
                "Please ensure you have a 'train' folder with subfolders for each disease class."
            )
            return
        
        # Check if train folder has subfolders
        train_classes = [d for d in os.listdir('train') 
                        if os.path.isdir(os.path.join('train', d))]
        
        if len(train_classes) == 0:
            messagebox.showerror(
                "Invalid Training Data",
                "The 'train' folder must contain subfolders for each disease class.\n"
                "Each subfolder should contain images of that disease."
            )
            return
        
        # Confirm training
        result = messagebox.askyesno(
            "Start Training",
            f"Found {len(train_classes)} disease classes:\n" + 
            "\n".join(train_classes[:5]) + 
            ("\n..." if len(train_classes) > 5 else "") +
            f"\n\nThis will train a new model and may take 15-30 minutes.\n"
            "Continue with training?"
        )
        
        if result:
            # Start training in background
            self.train_btn.config(state='disabled', text='Training...')
            self.training_status.config(text="Preparing training data...")
            self.training_progress.config(value=10)
            
            thread = threading.Thread(target=self._real_training_thread)
            thread.daemon = True
            thread.start()
    
    def _real_training_thread(self):
        """Real training thread"""
        try:
            # Update GUI
            self.root.after(0, self._update_training_status, "Creating model architecture...", 20)
            
            # Check and prepare data
            self.root.after(0, self._update_training_status, "Preparing training data...", 30)
            
            train_path = 'train'
            classes = [d for d in os.listdir(train_path) 
                      if os.path.isdir(os.path.join(train_path, d))]
            
            # Update class names
            self.detector.class_names = sorted(classes)
            
            # Create model with correct number of classes
            self.detector.create_lightweight_model(num_classes=len(classes))
            
            # Prepare data split
            self.root.after(0, self._update_training_status, "Splitting training/validation data...", 40)
            self._prepare_train_val_split()
            
            # Prepare data generators
            self.root.after(0, self._update_training_status, "Loading data generators...", 50)
            train_gen, val_gen, _ = self.detector.prepare_data_generators(
                'temp_train', 'temp_val', 'temp_val'
            )
            
            # Training phase
            self.root.after(0, self._update_training_status, "Training model (this may take a while)...", 60)
            
            # Custom callback to update GUI during training
            class GUICallback(keras.callbacks.Callback):
                def __init__(self, gui_updater):
                    self.gui_updater = gui_updater
                    
                def on_epoch_end(self, epoch, logs=None):
                    progress = 60 + (epoch / 25) * 25  # 60% to 85%
                    self.gui_updater(f"Training epoch {epoch+1}/25...", progress)
            
            gui_callback = GUICallback(
                lambda msg, prog: self.root.after(0, self._update_training_status, msg, prog)
            )
            
            # Training callbacks
            callbacks = [
                keras.callbacks.EarlyStopping(
                    monitor='val_accuracy',
                    patience=8,
                    restore_best_weights=True,
                    verbose=1
                ),
                keras.callbacks.ReduceLROnPlateau(
                    monitor='val_loss',
                    factor=0.3,
                    patience=4,
                    min_lr=1e-7,
                    verbose=1
                ),
                keras.callbacks.ModelCheckpoint(
                    'best_tomato_model.h5',
                    monitor='val_accuracy',
                    save_best_only=True,
                    verbose=1
                ),
                gui_callback
            ]
            
            # Train the model
            history = self.detector.model.fit(
                train_gen,
                epochs=25,
                validation_data=val_gen,
                callbacks=callbacks,
                verbose=1
            )
            
            # Fine-tuning
            self.root.after(0, self._update_training_status, "Fine-tuning model...", 85)
            self.detector.fine_tune_model(train_gen, val_gen, epochs=10)
            
            # Save model
            self.root.after(0, self._update_training_status, "Saving model...", 95)
            self.detector.save_model('trained_tomato_model.h5')
            
            # Evaluate
            self.root.after(0, self._update_training_status, "Evaluating performance...", 98)
            metrics = self.detector.evaluate_model(val_gen)
            
            # Clean up
            self._cleanup_temp_dirs()
            
            # Update GUI
            self.model_loaded = True
            self.root.after(0, self._training_completed, metrics)
            
        except Exception as e:
            self.root.after(0, self._training_failed, str(e))
    
    def _update_training_status(self, message, progress):
        """Update training status in GUI"""
        self.training_status.config(text=message)
        self.training_progress.config(value=progress)
        self.root.update_idletasks()
    
    def _training_completed(self, metrics):
        """Handle training completion"""
        self.train_btn.config(state='normal', text='🎯 Train with Real Data')
        self.training_status.config(
            text=f"Training completed! Accuracy: {metrics['accuracy']:.3f}",
            fg='#27ae60'
        )
        self.training_progress.config(value=100)
        
        # Update model status
        self.status_label.config(
            text="Trained Model Loaded ✓",
            fg='#27ae60'
        )
        
        messagebox.showinfo(
            "Training Complete!",
            f"Model training completed successfully!\n\n"
            f"Performance Metrics:\n"
            f"• Accuracy: {metrics['accuracy']:.3f}\n"
            f"• F1-Score: {metrics['f1_score']:.3f}\n"
            f"• Precision: {metrics['precision']:.3f}\n"
            f"• Recall: {metrics['recall']:.3f}\n\n"
            f"The model is now ready for disease prediction!"
        )
    
    def _training_failed(self, error_msg):
        """Handle training failure"""
        self.train_btn.config(state='normal', text='🎯 Train with Real Data')
        self.training_status.config(
            text="Training failed",
            fg='#e74c3c'
        )
        self.training_progress.config(value=0)
        
        # Clean up temp directories
        self._cleanup_temp_dirs()
        
        messagebox.showerror(
            "Training Failed",
            f"Model training failed with error:\n\n{error_msg}\n\n"
            f"Please check your training data and try again."
        )
    
    def upload_image(self):
        """Handle image upload"""
        file_types = [
            ('Image files', '*.jpg *.jpeg *.png *.bmp *.tiff'),
            ('All files', '*.*')
        ]
        
        file_path = filedialog.askopenfilename(
            title="Select Tomato Leaf Image",
            filetypes=file_types
        )
        
        if file_path:
            self.current_image_path = file_path
            self.display_image(file_path)
            self.predict_btn.config(state='normal')
            
            # Reset results
            self.disease_label.config(text="Disease: Not analyzed")
            self.confidence_label.config(text="Confidence: N/A")
            self.time_label.config(text="Processing Time: N/A")
    
    def display_image(self, image_path):
        """Display the uploaded image"""
        try:
            # Open and resize image
            image = Image.open(image_path)
            image.thumbnail((300, 300), Image.Resampling.LANCZOS)
            
            # Convert to PhotoImage
            photo = ImageTk.PhotoImage(image)
            
            # Update label
            self.image_label.config(image=photo, text="")
            self.image_label.image = photo  # Keep a reference
            
        except Exception as e:
            messagebox.showerror("Error", f"Could not load image: {str(e)}")
    
    def predict_disease(self):
        """Handle disease prediction"""
        if not self.model_loaded:
            messagebox.showerror("Error", "Model not loaded. Please load a model first.")
            return
        
        if not self.current_image_path:
            messagebox.showerror("Error", "Please upload an image first.")
            return
        
        # Start progress bar
        self.progress.start(10)
        self.predict_btn.config(state='disabled')
        
        # Run prediction in separate thread to prevent GUI freezing
        thread = threading.Thread(target=self._predict_thread)
        thread.daemon = True
        thread.start()
    
    def _predict_thread(self):
        """Prediction thread"""
        try:
            disease, confidence, inference_time = self.detector.predict_disease(
                self.current_image_path
            )
            
            # Update GUI in main thread
            self.root.after(0, self._update_results, disease, confidence, inference_time)
            
        except Exception as e:
            self.root.after(0, self._show_error, str(e))
    
    def _update_results(self, disease, confidence, inference_time):
        """Update results in GUI"""
        # Stop progress bar
        self.progress.stop()
        self.predict_btn.config(state='normal')
        
        # Format disease name
        disease_display = disease.replace('_', ' ').title()
        
        # Update labels
        self.disease_label.config(
            text=f"Disease: {disease_display}",
            fg='#e74c3c' if disease != 'healthy' else '#27ae60'
        )
        self.confidence_label.config(
            text=f"Confidence: {confidence:.2%}"
        )
        self.time_label.config(
            text=f"Processing Time: {inference_time:.3f}s"
        )
    
    def _show_error(self, error_msg):
        """Show error message"""
        self.progress.stop()
        self.predict_btn.config(state='normal')
        messagebox.showerror("Prediction Error", f"Error during prediction: {error_msg}")
    
    def create_demo_model(self):
        """Create demo model via GUI"""
        # Check if we should train with real data instead
        if os.path.exists('train') and os.path.isdir('train'):
            result = messagebox.askyesno(
                "Training Data Found",
                "Found 'train' folder with training data!\n\n"
                "Would you like to train with real data instead of creating a demo model?\n\n"
                "• Yes: Train with your tomato disease data (recommended)\n"
                "• No: Create demo model for testing interface only"
            )
            if result:
                self.train_with_data()
                return
        
        try:
            # Disable button during creation
            self.demo_model_btn.config(state='disabled', text='Creating...')
            self.root.update()
            
            self._create_demo_model()
            
            # Update status
            self.status_label.config(
                text="Demo Model Created ✓",
                fg='#f39c12'
            )
            
            messagebox.showinfo(
                "Success", 
                "Demo model created successfully!\n\n"
                "Note: This model has random weights and is for testing only.\n"
                "For production use, train with real tomato disease data."
            )
            
        except Exception as e:
            messagebox.showerror("Error", f"Could not create demo model: {str(e)}")
        finally:
            self.demo_model_btn.config(state='normal', text='🔧 Create Demo Model')
    
    def load_model(self):
        """Load model file"""
        file_path = filedialog.askopenfilename(
            title="Select Model File",
            filetypes=[('Model files', '*.h5'), ('All files', '*.*')]
        )
        
        if file_path:
            try:
                self.detector.load_model(file_path)
                self.model_loaded = True
                self.status_label.config(
                    text="Model Loaded ✓",
                    fg='#27ae60'
                )
                messagebox.showinfo("Success", "Model loaded successfully!")
            except Exception as e:
                messagebox.showerror("Error", f"Could not load model: {str(e)}")
    
    def run(self):
        """Start the GUI application"""
        self.root.mainloop()

# Training and evaluation script
def train_model_pipeline():
    """Complete training pipeline"""
    # Initialize detector
    detector = TomatoDiseaseDetector()
    
    # Create model
    model = detector.create_lightweight_model()
    print("Model created successfully!")
    
    # Print model summary
    print("\nModel Architecture:")
    model.summary()
    
    # Calculate model size
    model.save('temp_model.h5')
    model_size = os.path.getsize('temp_model.h5') / (1024 * 1024)
    print(f"\nModel Size: {model_size:.2f} MB")
    os.remove('temp_model.h5')
    
    # Note: Uncomment and modify paths below to train with your dataset
    """
    # Prepare data (modify paths as needed)
    train_dir = 'path/to/train'
    val_dir = 'path/to/validation'
    test_dir = 'path/to/test'
    
    train_gen, val_gen, test_gen = detector.prepare_data_generators(
        train_dir, val_dir, test_dir
    )
    
    # Train model
    print("Starting training...")
    history = detector.train_model(train_gen, val_gen, epochs=30)
    
    # Fine-tune model
    print("Starting fine-tuning...")
    history_fine = detector.fine_tune_model(train_gen, val_gen, epochs=10)
    
    # Evaluate model
    print("Evaluating model...")
    metrics = detector.evaluate_model(test_gen)
    
    # Save model
    detector.save_model('tomato_disease_model.h5')
    
    # Optimize for mobile deployment
    detector.optimize_for_mobile()
    """
    
    return detector

# Main execution
if __name__ == "__main__":
    print("🍅 Tomato Leaf Disease Detection System")
    print("=" * 50)
    
    try:
        # Choose mode
        mode = input("Choose mode:\n1. Train new model\n2. Run GUI application\nEnter choice (1 or 2): ")
        
        if mode == "1":
            print("\nTraining mode selected...")
            detector = train_model_pipeline()
            print("Training pipeline completed!")
        
        elif mode == "2":
            print("\nStarting GUI application...")
            app = TomatoDiseaseGUI()
            app.run()
        
        else:
            print("Invalid choice. Starting GUI by default...")
            app = TomatoDiseaseGUI()
            app.run()
            
    except KeyboardInterrupt:
        print("\nApplication terminated by user.")
    except Exception as e:
        print(f"\nError: {e}")
        print("Please check your Python environment and required packages.")
        input("Press Enter to exit...")