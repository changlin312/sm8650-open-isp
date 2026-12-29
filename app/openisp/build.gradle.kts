plugins {
    id("com.android.application") version "8.10.1"
    id("org.jetbrains.kotlin.android") version "2.3.0"
    id("org.jetbrains.kotlin.plugin.compose") version "2.3.0"
}

val repoRoot = rootProject.projectDir.parentFile.parentFile
val localDataDir = File(repoRoot, "local_data")
val qairtRoot = System.getenv("QAIRT_ROOT")
    ?: providers.gradleProperty("qairtRoot").orNull
    ?: "C:/QualcomnSDK/qairt/2.53.0.261127"

layout.buildDirectory.set(File(localDataDir, "outputs/openisp_gradle_build"))

val stagedJniDir = layout.buildDirectory.dir("staged_jni")
val stagedAssetsDir = layout.buildDirectory.dir("staged_assets")

val stageNativeLibs by tasks.registering(Copy::class) {
    val engineSo = File(localDataDir, "build_android_arm64/libmyrawpipe.so")
    val qnnHtp = File(qairtRoot, "lib/aarch64-android/libQnnHtp.so")
    val qnnStub = File(qairtRoot, "lib/aarch64-android/libQnnHtpV75Stub.so")
    val qnnSys = File(qairtRoot, "lib/aarch64-android/libQnnSystem.so")
    val qnnSkel = File(qairtRoot, "lib/hexagon-v75/unsigned/libQnnHtpV75Skel.so")

    from(engineSo, qnnHtp, qnnStub, qnnSys, qnnSkel)
    into(stagedJniDir.map { it.dir("arm64-v8a") })
}

val stageModelAssets by tasks.registering(Copy::class) {
    // Default: JDD-HP3-v2 (single-stage Bayer -> Linear RGB on HTP v75)
    // Fallback: swap back to pmrid_hp3_v2_w8a16_v75.bin / pmrid_hp3_isz_v2_w8a16_v75.bin
    val model1x = File(localDataDir, "qnn_binaries/jdd_hp3_v2_w8a16_v75.bin")
    val modelIsz = File(localDataDir, "qnn_binaries/jdd_hp3_v2_isz_w8a16_v75.bin")
    val modelVideo = File(localDataDir, "qnn_binaries/video_denoise_c24_res_qat_nhwc_w8a8_v75.bin")
    val noise1x = File(repoRoot, "manifests/hp3_eld_noise_profile_1.0x.json")
    val noiseIsz = File(repoRoot, "manifests/hp3_eld_noise_profile_2.0x.json")
    val noiseUw = File(repoRoot, "manifests/uw_eld_noise_profile_0.7x.json")

    from(model1x, modelIsz, modelVideo, noise1x, noiseIsz, noiseUw)
    into(stagedAssetsDir.map { it.dir("models") })
}

android {
    namespace = "com.sm8650.openisp"
    compileSdk = 36

    defaultConfig {
        applicationId = "com.sm8650.openisp"
        minSdk = 31
        targetSdk = 35
        versionCode = 9
        versionName = "1.7.0-s1-s2"

        ndk {
            abiFilters += listOf("arm64-v8a")
        }
    }

    val sharedKeystore = File(localDataDir, "outputs/openisp_build/debug.keystore")
    signingConfigs {
        if (sharedKeystore.exists()) {
            getByName("debug") {
                storeFile = sharedKeystore
                storePassword = "android"
                keyAlias = "androiddebugkey"
                keyPassword = "android"
            }
        }
    }

    buildTypes {
        debug {
            isMinifyEnabled = false
            signingConfig = signingConfigs.getByName("debug")
        }
        release {
            isMinifyEnabled = false
            signingConfig = signingConfigs.getByName("debug")
        }
    }

    sourceSets {
        getByName("main") {
            manifest.srcFile("AndroidManifest.xml")
            java.srcDirs("src")
            res.srcDirs("res")
            jniLibs.srcDirs(stagedJniDir)
            assets.srcDirs(stagedAssetsDir)
        }
    }

    androidResources {
        // Keep model binaries & JSON uncompressed so AssetManager.openFd().getLength() works
        noCompress += listOf("bin", "json")
    }

    packaging {
        jniLibs {
            useLegacyPackaging = true
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    buildFeatures {
        compose = true
    }
}

kotlin {
    compilerOptions {
        jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17)
    }
}

tasks.named("preBuild") {
    dependsOn(stageNativeLibs, stageModelAssets)
}

dependencies {
    val mochiVersion = "0.7.0"
    implementation("io.github.feice11:mochi-compose:$mochiVersion")
    implementation("io.github.feice11:mochi-icons:$mochiVersion")

    implementation("androidx.activity:activity-compose:1.10.1")
    implementation("androidx.core:core-ktx:1.15.0")
    implementation("androidx.compose.foundation:foundation:1.8.2")
    implementation("androidx.compose.ui:ui:1.8.2")
    implementation("org.jetbrains.kotlinx:kotlinx-collections-immutable:0.3.8")
}
