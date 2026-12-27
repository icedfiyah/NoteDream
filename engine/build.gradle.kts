// engine/build.gradle.kts — NoteDream native inference engine (Android library).
//
// Target: Snapdragon 865+ (SM8250-AB), arm64-v8a only.
// Native side: CMake -> src/main/cpp/CMakeLists.txt (C++20).

plugins {
    id("com.android.library")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.serialization")
}

android {
    namespace = "com.notedream.engine"
    compileSdk = 34
    ndkVersion = "26.3.11579264"

    defaultConfig {
        minSdk = 29

        ndk {
            abiFilters += listOf("arm64-v8a")
        }

        externalNativeBuild {
            cmake {
                cppFlags += listOf("-std=c++20")
                arguments += listOf(
                    "-DANDROID_STL=c++_shared",
                    "-DNOTEDREAM_ENABLE_VULKAN=ON",
                    "-DNOTEDREAM_ENABLE_OPENCL=ON",
                    "-DNOTEDREAM_LLAMA_VULKAN=ON",
                    "-DGGML_VULKAN_SHADERC_SOURCE_DIR=F:/Android/shaderc",
                    "-DGGML_VULKAN_SHADERS_GEN_TOOLCHAIN=${projectDir}/src/main/cpp/cmake/host-msvc-toolchain.cmake"
                )
            }
        }
    }

    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.22.1"
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }

    buildFeatures {
        buildConfig = true
    }
}

dependencies {
    implementation(libs.kotlinx.coroutines.android)
    implementation(libs.kotlinx.serialization.json)
}