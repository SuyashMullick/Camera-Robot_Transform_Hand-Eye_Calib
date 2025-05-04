import matplotlib.pyplot as plt
import os

def plot_noise_vs_error(noise_levels, rot_errors, trans_errors, output_path="experiments/noise_vs_accuracy.png"):
    """
    Plots Rotation and Translation errors against Noise levels.
    noise_levels: list of noise values (x-axis)
    rot_errors: list of rotation errors (y-axis 1)
    trans_errors: list of translation errors (y-axis 2)
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 10))
    
    # Plot Rotation Error
    ax1.plot(noise_levels, rot_errors, 'o-', color='b', label='Rotation Error')
    ax1.set_title('Rotation Error vs Noise Level')
    ax1.set_xlabel('Noise Level (Arbitrary Scale: Deg/cm)')
    ax1.set_ylabel('Rotation Error (degrees)')
    ax1.grid(True)
    ax1.legend()
    
    # Plot Translation Error
    ax2.plot(noise_levels, trans_errors, 's-', color='r', label='Translation Error')
    ax2.set_title('Translation Error vs Noise Level')
    ax2.set_xlabel('Noise Level (Arbitrary Scale: Deg/cm)')
    ax2.set_ylabel('Translation Error (cm)')
    ax2.grid(True)
    ax2.legend()
    
    plt.tight_layout()
    
    # Create directory if needed
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    plt.savefig(output_path)
    print(f"Plot saved to {output_path}")
    plt.close()
