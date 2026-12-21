// Build on a clean release host with GOOS=windows GOARCH=amd64 and -trimpath.
package main

import (
	"archive/zip"
	"bytes"
	"crypto/sha256"
	_ "embed"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"syscall"
	"time"
)

var displayVersion string // injected from the archived viewer_version.py

//go:embed runtime.zip
var runtimeData []byte

//go:embed viewer.zip
var viewerData []byte

func unpack(root string, data []byte) error {
	z, err := zip.NewReader(bytes.NewReader(data), int64(len(data)))
	if err != nil {
		return err
	}
	for _, f := range z.File {
		if f.FileInfo().IsDir() {
			continue
		}
		name := filepath.FromSlash(f.Name)
		if !filepath.IsLocal(name) || !f.Mode().IsRegular() {
			return fmt.Errorf("invalid package member %q", name)
		}
		dst := filepath.Join(root, name)
		if err = os.MkdirAll(filepath.Dir(dst), 0700); err != nil {
			return err
		}
		in, err := f.Open()
		if err != nil {
			return err
		}
		out, err := os.OpenFile(dst, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0600)
		if err != nil {
			in.Close()
			return err
		}
		_, copyErr := io.Copy(out, in)
		in.Close()
		closeErr := out.Close()
		if copyErr != nil {
			return copyErr
		}
		if closeErr != nil {
			return closeErr
		}
	}
	return nil
}

func run(root string, args ...string) error {
	cmd := exec.Command(filepath.Join(root, "runtime", "python.exe"), append([]string{"-I", "-B", "-X", "utf8"}, args...)...)
	cmd.Dir = root
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	return cmd.Run()
}

// Windows can briefly deny a directory rename while a file used by
// the self-test is still open. Keep the verified staging tree intact.
func installVerified(temp, dest string) error {
	deadline := time.Now().Add(15 * time.Second)
	for delay := 100 * time.Millisecond; ; delay = min(delay*2, time.Second) {
		err := os.Rename(temp, dest)
		if err == nil {
			return nil
		}
		if !(errors.Is(err, syscall.ERROR_ACCESS_DENIED) ||
			errors.Is(err, syscall.Errno(32)) || errors.Is(err, syscall.Errno(33))) {
			return err
		}
		remaining := time.Until(deadline)
		if remaining <= 0 {
			return err
		}
		fmt.Println("安装目录暂时被占用，正在自动重试…")
		time.Sleep(min(delay, remaining))
	}
}

func mainTask() error {
	for _, k := range []string{"AUCTION_PEER", "AUCTION_SAVE_IMAGES", "AUCTION_PERF_LOG"} {
		os.Setenv(k, "0")
	}
	local, err := os.UserCacheDir()
	if err != nil {
		return err
	}
	parent := filepath.Join(local, "AuctionViewerReleases")
	if err = os.MkdirAll(parent, 0700); err != nil {
		return err
	}
	hash := sha256.New()
	hash.Write(runtimeData)
	hash.Write(viewerData)
	dest := filepath.Join(parent, fmt.Sprintf("%s-%x", displayVersion, hash.Sum(nil)[:8]))
	if _, err = os.Stat(filepath.Join(dest, "ready")); os.IsNotExist(err) {
		temp, err := os.MkdirTemp(parent, "setup-")
		if err != nil {
			return err
		}
		defer os.RemoveAll(temp)
		fmt.Println("1/3  正在解压离线运行环境，请稍候…")
		if err = unpack(temp, runtimeData); err != nil {
			return err
		}
		if err = unpack(temp, viewerData); err != nil {
			return err
		}
		fmt.Println("2/3  正在准备本地模型…")
		if err = run(temp, "setup_assets.py"); err != nil {
			return err
		}
		fmt.Println("3/3  正在检查识别、估值和悬浮窗…")
		if err = run(temp, "check.py"); err != nil {
			return err
		}
		if err = os.WriteFile(filepath.Join(temp, "ready"), []byte(displayVersion), 0600); err != nil {
			return err
		}
		if err = installVerified(temp, dest); err != nil {
			return err
		}
	} else if err != nil {
		return err
	}
	if err = run(dest, "check.py", "--assets"); err != nil {
		return err
	}
	if len(os.Args) == 2 && os.Args[1] == "--check" {
		return run(dest, "check.py")
	}
	if len(os.Args) == 2 && strings.EqualFold(filepath.Ext(os.Args[1]), ".json") {
		filename, err := filepath.Abs(os.Args[1])
		if err != nil {
			return err
		}
		err = run(dest, "app/replay_diagnostic.py", filename)
		fmt.Println("按回车关闭。")
		var line string
		fmt.Scanln(&line)
		return err
	}
	fmt.Println("正在启动拍卖助手…")
	cmd := exec.Command(filepath.Join(dest, "runtime", "pythonw.exe"), "-B", "-E", "-s", "-X", "utf8", filepath.Join(dest, "app", "desktop.py"))
	cmd.Dir = dest
	return cmd.Start()
}
func main() {
	syscall.NewLazyDLL("kernel32.dll").NewProc("SetConsoleOutputCP").Call(65001)
	if err := mainTask(); err != nil {
		fmt.Fprintln(os.Stderr, "安装或启动失败。请检查磁盘空间及文件完整性。", err)
		if len(os.Args) == 1 {
			fmt.Println("按回车退出。")
			var s string
			fmt.Scanln(&s)
		}
		os.Exit(1)
	}
}
